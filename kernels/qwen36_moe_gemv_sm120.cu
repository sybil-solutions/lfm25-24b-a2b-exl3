// qwen36_moe_gemv_sm120.cu - Blackwell sm_120 Zero-Spill FP32 EXL3 MoE GEMV (256 Experts, 3-bit mul1!)
//   - q36_moe_gemv_m1_kernel<bits, c_fp32>: M=1 with Split-K (~48-64 regs, 0 stack, 0 spill!)
//   - q36_moe_gemv_single_kernel<bits, c_fp32>: M=2..8 singleton (cnt==1) groups at M=1 reg count!
//   - q36_moe_group_slots_256_split: Partitions M*8 slots across 256 experts into singleton (GEMV) + multi-token (MMA)!

#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include "exllamav3_ext/ptx.cuh"

namespace q36_moe_gemv_ns {

constexpr int THREADS = 128;
constexpr int COUNTERS_CAP = 8192;
constexpr int QW4_MAX_GRPS = 384;
constexpr float R_SCALE = 0.088388347648f;

// Exact mul1 (cb == 2) constants
constexpr uint32_t MUL1_M  = 0x83DCD12Du;
constexpr uint32_t MAGIC_U = 0x4B000000u;
constexpr float    MAGIC_F = 8389118.0f;
constexpr float    K_INV   = 0.00676727294921875f;
constexpr float    K_RESID = -0.0018157958984375f;

__device__ __forceinline__ uint32_t dp4a_uu(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ float mul1_w_fp32(uint32_t w) {
  uint32_t fb = dp4a_uu(w * MUL1_M, 0x01010101u, MAGIC_U);
  return __uint_as_float(fb) - MAGIC_F;
}

template <int POS>
__device__ __forceinline__ uint32_t bfe16_imm(uint32_t src) {
  if constexpr (POS == 0) return src & 0xffffu;
  else if constexpr (POS == 16) return src >> 16;
  else if constexpr (POS == 8) return __byte_perm(src, 0u, 0x7721u);
  else {
    uint32_t dst;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(POS));
    return dst;
  }
}

__device__ __forceinline__ void shuffle_had_f4x32(float& v0, float& v1, float& v2, float& v3, int lane) {
  #pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    float o0 = __shfl_xor_sync(0xffffffffu, v0, mask);
    float o1 = __shfl_xor_sync(0xffffffffu, v1, mask);
    float o2 = __shfl_xor_sync(0xffffffffu, v2, mask);
    float o3 = __shfl_xor_sync(0xffffffffu, v3, mask);
    bool neg = (lane & mask) != 0;
    v0 = neg ? (o0 - v0) : (v0 + o0);
    v1 = neg ? (o1 - v1) : (v1 + o1);
    v2 = neg ? (o2 - v2) : (v2 + o2);
    v3 = neg ? (o3 - v3) : (v3 + o3);
  }
}

__device__ __forceinline__ void had128_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  float s0 = v0 + v1, d0 = v0 - v1;
  float s1 = v2 + v3, d1 = v2 - v3;
  float h0 = s0 + s1, h1 = d0 + d1;
  float h2 = s0 - s1, h3 = d0 - d1;
  shuffle_had_f4x32(h0, h1, h2, h3, lane);
  v0 = h0 * R_SCALE;
  v1 = h1 * R_SCALE;
  v2 = h2 * R_SCALE;
  v3 = h3 * R_SCALE;
}

template <int S2>
__device__ __forceinline__ void ext8_k3_imm(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7)
{
  uint32_t t_hi = (S2 == 0) ? b : __funnelshift_r(b, a, S2);
  uint32_t t_lo = (S2 + 12 >= 32) ? (a >> (S2 + 12 - 32)) : __funnelshift_r(b, a, S2 + 12);
  w7 = t_hi & 0xffffu;
  w6 = bfe16_imm<3>(t_hi); w5 = bfe16_imm<6>(t_hi); w4 = bfe16_imm<9>(t_hi);
  w3 = t_lo & 0xffffu;
  w2 = bfe16_imm<3>(t_lo); w1 = bfe16_imm<6>(t_lo); w0 = bfe16_imm<9>(t_lo);
}

__device__ __forceinline__ void ext8_k4(
    uint32_t a, uint32_t b,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7)
{
  uint32_t t_lo = __funnelshift_r(b, a, 16);
  w7 = b & 0xffffu;
  w6 = bfe16_imm<4>(b); w5 = bfe16_imm<8>(b); w4 = bfe16_imm<12>(b);
  w3 = t_lo & 0xffffu;
  w2 = bfe16_imm<4>(t_lo); w1 = bfe16_imm<8>(t_lo); w0 = bfe16_imm<12>(t_lo);
}

__device__ __forceinline__ void accum8_fp32(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7,
    float a0, float a1, float a2, float a3,
    float& fa0, float& fa1)
{
  fa0 = fmaf(a0, mul1_w_fp32(w0), fa0);
  fa0 = fmaf(a1, mul1_w_fp32(w1), fa0);
  fa0 = fmaf(a2, mul1_w_fp32(w2), fa0);
  fa0 = fmaf(a3, mul1_w_fp32(w3), fa0);
  fa1 = fmaf(a0, mul1_w_fp32(w4), fa1);
  fa1 = fmaf(a1, mul1_w_fp32(w5), fa1);
  fa1 = fmaf(a2, mul1_w_fp32(w6), fa1);
  fa1 = fmaf(a3, mul1_w_fp32(w7), fa1);
}

template <int bits>
__device__ __forceinline__ void gemv_4tile_accum_full(
    const uint32_t* __restrict__ B32,
    size_t row_stride,
    const float* __restrict__ sh_ah,
    float* __restrict__ sh_red,
    int kb0,
    int nrows,
    int nb128,
    int warp,
    int lane)
{
  constexpr int TWORDS = 8 * bits;
  const int wn = warp & 1;
  const int wk = warp >> 1;
  const int mid = nrows >> 1;
  const int r_begin = wk ? mid : 0;
  const int r_end   = wk ? nrows : mid;

  const int tile_base = nb128 * 8 + wn * 4;
  const uint32_t* bp = B32 + (size_t)(kb0 + r_begin) * row_stride + (size_t)tile_base * TWORDS;
  const int prev_lane = (lane & 24) | ((lane + 7) & 7);

  float fa0 = 0.0f, fa1 = 0.0f;
  if constexpr (bits == 3) {
    // Coalesced 16-byte cp.async double-buffered warp loader (24 uint4 = 384 B = 3 exact cache lines!)
    // Eliminates 3x cache-line transaction amplification from stride-3 scalar loads; gcd(3,32)=1 -> 0 SMEM bank conflicts!
    uint32_t* sh_w = reinterpret_cast<uint32_t*>(sh_red) + warp * 192;
    const uint4* bp4 = reinterpret_cast<const uint4*>(bp);
    const size_t stride4 = row_stride >> 2;
    const int n_iter = r_end - r_begin;
    auto prefetch_row = [&](int i, int stg) {
      if (i < n_iter && lane < 24) {
        cp_async(sh_w + stg * 96 + lane * 4, bp4 + (size_t)i * stride4 + lane);
      }
      cp_async_fence();
    };
    if (n_iter > 0) prefetch_row(0, 0);
    int cur = 0;
    for (int i = 0; i < n_iter; ++i) {
      const int r = r_begin + i;
      prefetch_row(i + 1, cur ^ 1);
      cp_async_wait<1>();
      __syncwarp();
      const uint32_t* row_s = sh_w + cur * 96 + 3 * lane;
      uint32_t a0 = row_s[0], b0 = row_s[1], c0 = row_s[2];
      __syncwarp();
      uint32_t prev = __shfl_sync(0xffffffffu, c0, prev_lane);
      const float4* af4 = (const float4*)(sh_ah + (r << 4));
      uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
      {
        float4 p0 = af4[0], p2 = af4[2];
        ext8_k3_imm<8>(prev, a0, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.x, p0.y, p2.x, p2.y, fa0, fa1);
        ext8_k3_imm<16>(a0, b0, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.z, p0.w, p2.z, p2.w, fa0, fa1);
      }
      {
        float4 p1 = af4[1], p3 = af4[3];
        ext8_k3_imm<24>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.x, p1.y, p3.x, p3.y, fa0, fa1);
        ext8_k3_imm<0>(b0, c0, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.z, p1.w, p3.z, p3.w, fa0, fa1);
      }
      cur ^= 1;
    }
    cp_async_wait<0>();
    __syncthreads();
  } else { // bits == 4
    const uint4* bp4 = reinterpret_cast<const uint4*>(bp) + lane;
    const size_t stride4 = row_stride >> 2;
    uint4 r0 = (r_begin < r_end) ? __ldcs(bp4) : make_uint4(0u, 0u, 0u, 0u);
    uint4 r1 = (r_begin + 1 < r_end) ? __ldcs(bp4 + stride4) : make_uint4(0u, 0u, 0u, 0u);
    for (int r = r_begin; r < r_end; ++r) {
      uint4 r2 = (r + 2 < r_end) ? __ldcs(bp4 + (size_t)(r - r_begin + 2) * stride4) : make_uint4(0u, 0u, 0u, 0u);
      uint32_t prev = __shfl_sync(0xffffffffu, r0.w, prev_lane);
      const float4* af4 = (const float4*)(sh_ah + (r << 4));
      uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
      {
        float4 p0 = af4[0], p2 = af4[2];
        ext8_k4(prev, r0.x, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.x, p0.y, p2.x, p2.y, fa0, fa1);
        ext8_k4(r0.x, r0.y, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p0.z, p0.w, p2.z, p2.w, fa0, fa1);
      }
      {
        float4 p1 = af4[1], p3 = af4[3];
        ext8_k4(r0.y, r0.z, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.x, p1.y, p3.x, p3.y, fa0, fa1);
        ext8_k4(r0.z, r0.w, w0, w1, w2, w3, w4, w5, w6, w7);
        accum8_fp32(w0, w1, w2, w3, w4, w5, w6, w7, p1.z, p1.w, p3.z, p3.w, fa0, fa1);
      }
      r0 = r1; r1 = r2;
    }
  }
  const int col0 = wn * 64 + (lane >> 3) * 16 + (lane & 7);
  sh_red[wk * 128 + col0]     = fa0;
  sh_red[wk * 128 + col0 + 8] = fa1;
}

template <bool c_fp32>
__device__ __forceinline__ void store_had128_out(
    const float* __restrict__ sh_vals,
    const half* __restrict__ svh,
    void* __restrict__ C,
    int base,
    int lane)
{
  float4 v = *(const float4*)(sh_vals + lane * 4);
  had128_reg(v.x, v.y, v.z, v.w, lane);
  const uint2 sv = *(const uint2*)(svh + base);
  const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
  const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
  v.x *= __low2float(s0); v.y *= __high2float(s0);
  v.z *= __low2float(s1); v.w *= __high2float(s1);
  if constexpr (c_fp32) {
    *(float4*)(((float*)C) + base) = v;
  } else {
    half2 h0 = __floats2half2_rn(v.x, v.y);
    half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&h0);
    u.y = *reinterpret_cast<uint32_t*>(&h1);
    *(uint2*)(((half*)C) + base) = u;
  }
}

__device__ __forceinline__ float stage_all_had(
    const half* __restrict__ A,
    const half* __restrict__ suh,
    float* __restrict__ sh_ah,
    float* __restrict__ sh_wsum,
    int kc0,
    int nchunks,
    int warp,
    int lane)
{
  float lsum = 0.0f;
  for (int ch = warp; ch < nchunks; ch += 4) {
    const int base = (kc0 + ch) * 128 + (lane << 2);
    const uint2 av = *(const uint2*)(A + base);
    const uint2 sv = *(const uint2*)(suh + base);
    const half2 a0 = *reinterpret_cast<const half2*>(&av.x), a1 = *reinterpret_cast<const half2*>(&av.y);
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    float v0 = __low2float(a0) * __low2float(s0), v1 = __high2float(a0) * __high2float(s0);
    float v2 = __low2float(a1) * __low2float(s1), v3 = __high2float(a1) * __high2float(s1);
    had128_reg(v0, v1, v2, v3, lane);
    lsum += v0 + v1 + v2 + v3;
    *(float4*)(sh_ah + (ch << 7) + (lane << 2)) = make_float4(v0, v1, v2, v3);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
  if (lane == 0) sh_wsum[warp] = lsum;
  __syncthreads();
  float tot = sh_wsum[0] + sh_wsum[1] + sh_wsum[2] + sh_wsum[3];
  __syncthreads();
  return tot;
}

template <int bits, bool c_fp32>
__device__ __forceinline__ void moe_gemv_single_body(
    const half*     __restrict__ A,
    const uint32_t* __restrict__ B32,
    void*           __restrict__ C,
    const half*     __restrict__ suh,
    const half*     __restrict__ svh,
    int*            __restrict__ ws,
    int size_k,
    int size_n,
    int nb128,
    int g_tile,
    int total_g_tiles,
    int slice,
    int ksplit,
    float*    __restrict__ sh_ah,
    uint32_t* __restrict__ sh_extra)
{
  constexpr int TWORDS = 8 * bits;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int kchunks_total = size_k >> 7;
  const int kc0 = (kchunks_total * slice) / ksplit;
  const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
  const int nchunks = kc1 - kc0;
  if (nchunks <= 0) return;

  const float sum_a = stage_all_had(A, suh, sh_ah, reinterpret_cast<float*>(sh_extra), kc0, nchunks, warp, lane);
  const float aff = K_RESID * sum_a;
  const size_t row_stride = (size_t)(size_n >> 4) * TWORDS;

  float* sh_red = reinterpret_cast<float*>(sh_extra);
  gemv_4tile_accum_full<bits>(B32, row_stride, sh_ah, sh_red, kc0 << 3, nchunks << 3, nb128, warp, lane);
  __syncthreads();
  const float val = fmaf(K_INV, sh_red[tid] + sh_red[128 + tid], aff);
  if (ksplit == 1) {
    sh_ah[tid] = val;
    __syncthreads();
    if (warp == 0) store_had128_out<c_fp32>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane);
    return;
  }
  int* counters = ws;
  float* partials = (float*)(ws + COUNTERS_CAP);
  partials[(size_t)(slice * total_g_tiles + g_tile) * 128 + tid] = val;
  __threadfence();
  __syncthreads();
  if (tid == 0) ((int*)sh_ah)[0] = (atomicAdd(&counters[g_tile], 1) == ksplit - 1) ? 1 : 0;
  __syncthreads();
  const int is_last = ((int*)sh_ah)[0];
  __syncthreads();
  if (is_last) {
    float s = 0.0f;
    for (int sl = 0; sl < ksplit; ++sl)
      s += __ldcg(partials + (size_t)(sl * total_g_tiles + g_tile) * 128 + tid);
    sh_ah[tid] = s;
    __syncthreads();
    if (warp == 0) {
      store_had128_out<c_fp32>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane);
      if (lane == 0) counters[g_tile] = 0;
    }
  }
}

// 1. M=1 Ultra-Fast MoE GEMV (Split-K, dynamic SMEM = max_kc * 512 + 1024 B!)
template <int bits, bool c_fp32>
__global__ __launch_bounds__(THREADS, 4)
void q36_moe_gemv_m1_kernel(
    const half*     __restrict__ A_base,
    const uint16_t* __restrict__ B_base,
    void*           __restrict__ C_base,
    const int32_t*  __restrict__ topk_ids,
    const half*     __restrict__ suh_base,
    const half*     __restrict__ svh_base,
    int*            __restrict__ ws,
    uint64_t stride_b_u16,
    int top_k,
    int a_per_slot,
    int size_k,
    int size_n,
    int ksplit)
{
  const int nb128_total = size_n >> 7;
  const int total_g_tiles = top_k * nb128_total;
  const int slice  = blockIdx.x / total_g_tiles;
  const int g_tile = blockIdx.x % total_g_tiles;
  const int slot   = g_tile / nb128_total;
  const int nb128  = g_tile % nb128_total;
  const int exp_id = topk_ids[slot];

  const half*     A   = A_base + (size_t)(a_per_slot ? slot : 0) * size_k;
  const uint32_t* B32 = reinterpret_cast<const uint32_t*>(B_base + (size_t)exp_id * stride_b_u16);
  void*           C   = c_fp32
      ? (void*)((float*)C_base + (size_t)slot * size_n)
      : (void*)((half*)C_base  + (size_t)slot * size_n);
  const half*     suh = suh_base + (size_t)exp_id * size_k;
  const half*     svh = svh_base + (size_t)exp_id * size_n;

  const int max_kc = ((size_k >> 7) + ksplit - 1) / ksplit;
  extern __shared__ uint32_t smem[];
  float* sh_ah = reinterpret_cast<float*>(smem);
  uint32_t* sh_extra = smem + max_kc * 128;

  moe_gemv_single_body<bits, c_fp32>(
      A, B32, C, suh, svh, ws, size_k, size_n, nb128, g_tile, total_g_tiles,
      slice, ksplit, sh_ah, sh_extra);
}

// 2. M=2..8 Singleton (cnt==1) MoE GEMV (Split-K, up to 128 singletons!)
//    single_meta layout: [0] = n_single, [1..128] = slot_id[i], [129..256] = exp_id[i]
template <int bits, bool c_fp32>
__global__ __launch_bounds__(THREADS, 4)
void q36_moe_gemv_single_kernel(
    const half*     __restrict__ A_base,
    const uint16_t* __restrict__ B_base,
    void*           __restrict__ C_base,
    const int32_t*  __restrict__ single_meta,
    const half*     __restrict__ suh_base,
    const half*     __restrict__ svh_base,
    int*            __restrict__ ws,
    uint64_t stride_b_u16,
    int max_singles,
    int top_k,
    int a_per_slot,
    int size_k,
    int size_n,
    int ksplit)
{
  const int nb128_total = size_n >> 7;
  const int per_exp_ctas = nb128_total * ksplit;
  const int idx    = blockIdx.x / per_exp_ctas;
  if (idx >= single_meta[0]) return;
  const int rem    = blockIdx.x - idx * per_exp_ctas;
  const int nb128  = rem / ksplit;
  const int slice  = rem - nb128 * ksplit;
  const int g_tile = idx * nb128_total + nb128;
  const int total_g_tiles = max_singles * nb128_total;

  const int slot   = single_meta[1 + idx];
  const int exp_id = single_meta[129 + idx];
  const int a_row  = a_per_slot ? slot : (slot / top_k);

  const half*     A   = A_base + (size_t)a_row * size_k;
  const uint32_t* B32 = reinterpret_cast<const uint32_t*>(B_base + (size_t)exp_id * stride_b_u16);
  void*           C   = c_fp32
      ? (void*)((float*)C_base + (size_t)slot * size_n)
      : (void*)((half*)C_base  + (size_t)slot * size_n);
  const half*     suh = suh_base + (size_t)exp_id * size_k;
  const half*     svh = svh_base + (size_t)exp_id * size_n;

  const int max_kc = ((size_k >> 7) + ksplit - 1) / ksplit;
  extern __shared__ uint32_t smem[];
  float* sh_ah = reinterpret_cast<float*>(smem);
  uint32_t* sh_extra = smem + max_kc * 128;

  moe_gemv_single_body<bits, c_fp32>(
      A, B32, C, suh, svh, ws, size_k, size_n, nb128, g_tile, total_g_tiles,
      slice, ksplit, sh_ah, sh_extra);
}

// 3. Partition M<=16 routed slots (n_slots <= 128) across 256 experts into:
//    - single_meta (cnt == 1) -> q36_moe_gemv_single_kernel
//    - multi_meta  (cnt >= 2) -> qwen4_moe_grouped_splitk_kernel
// Grid: (1, 1, 1), Block: (256, 1, 1) -> ~3 us!
extern "C" __global__ void q36_moe_group_slots_256_split(
    const int32_t* __restrict__ topk_ids,
    int32_t*       __restrict__ single_meta,
    int32_t*       __restrict__ multi_meta,
    int n_slots)
{
  __shared__ int32_t sh_ids[1024];
  __shared__ int32_t sh_cnt[256];
  __shared__ int32_t sh_first[256];
  __shared__ int32_t sh_off[256];
  __shared__ int32_t sh_in_multi[256];
  const int tid = threadIdx.x; // 0..255
  for (int i = tid; i < n_slots; i += 256) sh_ids[i] = topk_ids[i];
  sh_cnt[tid] = 0;
  sh_first[tid] = -1;
  sh_in_multi[tid] = 0;
  __syncthreads();

  int cnt = 0, first_s = -1;
  for (int i = 0; i < n_slots; ++i) {
    if (sh_ids[i] == tid) {
      if (cnt == 0) first_s = i;
      cnt++;
    }
  }
  sh_cnt[tid] = cnt;
  sh_first[tid] = first_s;
  __syncthreads();

  if (tid == 0) {
    int ns = 0, nm = 0, m_off = 0;
    for (int ex = 0; ex < 256; ++ex) {
      int c = sh_cnt[ex];
      sh_off[ex] = m_off;
      if (c == 1 && ns < 128) {
        single_meta[1 + ns]   = sh_first[ex];
        single_meta[129 + ns] = ex;
        ns++;
      } else if (c >= 1) {
        sh_in_multi[ex] = 1;
        int rem = c, cur_off = m_off;
        while (rem > 0) {
          int take = (rem > 16) ? 16 : rem;
          multi_meta[1 + nm] = ex;
          multi_meta[1 + QW4_MAX_GRPS + nm] = cur_off;
          multi_meta[1 + 2 * QW4_MAX_GRPS + nm] = take;
          cur_off += take;
          rem -= take;
          nm++;
        }
        m_off += c;
      }
    }
    single_meta[0] = ns;
    multi_meta[0]  = nm;
    multi_meta[1 + 3 * QW4_MAX_GRPS + 1024] = m_off;
  }
  __syncthreads();

  if (sh_in_multi[tid]) {
    int p = sh_off[tid];
    int32_t* perm = multi_meta + (1 + 3 * QW4_MAX_GRPS);
    for (int i = 0; i < n_slots; ++i) if (sh_ids[i] == tid) perm[p++] = i;
  }
}

// 4. Fused Dual-Projection (gate + up in ONE launch via blockIdx.y in {0, 1}!) M=1 MoE GEMV!
//    Grid: (top_k * (size_n / 128) * ksplit, 2, 1), Block: (128, 1, 1)
template <int bits, bool c_fp32>
__global__ __launch_bounds__(THREADS, 4)
void q36_moe_gemv_m1_gu_dual_kernel(
    const half*     __restrict__ A_base,
    const uint16_t* __restrict__ B_g,
    const uint16_t* __restrict__ B_u,
    void*           __restrict__ C_g,
    void*           __restrict__ C_u,
    const int32_t*  __restrict__ topk_ids,
    const half*     __restrict__ suh_g,
    const half*     __restrict__ suh_u,
    const half*     __restrict__ svh_g,
    const half*     __restrict__ svh_u,
    int*            __restrict__ ws,
    uint64_t stride_b_u16,
    int top_k,
    int size_k,
    int size_n,
    int ksplit)
{
  const int is_u = blockIdx.y;
  const int nb128_total = size_n >> 7;
  const int per_mat_tiles = top_k * nb128_total;
  const int slice  = blockIdx.x / per_mat_tiles;
  const int loc_t  = blockIdx.x % per_mat_tiles;
  const int g_tile = is_u * per_mat_tiles + loc_t;
  const int slot   = loc_t / nb128_total;
  const int nb128  = loc_t % nb128_total;
  const int exp_id = topk_ids[slot];

  const uint16_t* B_base   = is_u ? B_u   : B_g;
  void*           C_base   = is_u ? C_u   : C_g;
  const half*     suh_base = is_u ? suh_u : suh_g;
  const half*     svh_base = is_u ? svh_u : svh_g;

  const uint32_t* B32 = reinterpret_cast<const uint32_t*>(B_base + (size_t)exp_id * stride_b_u16);
  void*           C   = c_fp32
      ? (void*)((float*)C_base + (size_t)slot * size_n)
      : (void*)((half*)C_base  + (size_t)slot * size_n);
  const half*     suh = suh_base + (size_t)exp_id * size_k;
  const half*     svh = svh_base + (size_t)exp_id * size_n;

  const int max_kc = ((size_k >> 7) + ksplit - 1) / ksplit;
  extern __shared__ uint32_t smem[];
  float* sh_ah = reinterpret_cast<float*>(smem);
  uint32_t* sh_extra = smem + max_kc * 128;

  moe_gemv_single_body<bits, c_fp32>(
      A_base, B32, C, suh, svh, ws, size_k, size_n, nb128, g_tile, 2 * per_mat_tiles,
      slice, ksplit, sh_ah, sh_extra);
}

// 5. Fused Dual-Projection (gate + up in ONE launch via blockIdx.y in {0, 1}!) M=2..8 Singleton MoE GEMV!
//    Grid: (max_singles * (size_n / 128) * ksplit, 2, 1), Block: (128, 1, 1)
template <int bits, bool c_fp32>
__global__ __launch_bounds__(THREADS, 4)
void q36_moe_gemv_single_gu_dual_kernel(
    const half*     __restrict__ A_base,
    const uint16_t* __restrict__ B_g,
    const uint16_t* __restrict__ B_u,
    void*           __restrict__ C_g,
    void*           __restrict__ C_u,
    const int32_t*  __restrict__ single_meta,
    const half*     __restrict__ suh_g,
    const half*     __restrict__ suh_u,
    const half*     __restrict__ svh_g,
    const half*     __restrict__ svh_u,
    int*            __restrict__ ws,
    uint64_t stride_b_u16,
    int max_singles,
    int top_k,
    int size_k,
    int size_n,
    int ksplit)
{
  const int is_u = blockIdx.y;
  const int nb128_total = size_n >> 7;
  const int per_exp_ctas = nb128_total * ksplit;
  const int idx    = blockIdx.x / per_exp_ctas;
  if (idx >= single_meta[0]) return;
  const int rem    = blockIdx.x - idx * per_exp_ctas;
  const int nb128  = rem / ksplit;
  const int slice  = rem - nb128 * ksplit;
  const int per_mat_tiles = max_singles * nb128_total;
  const int g_tile = is_u * per_mat_tiles + idx * nb128_total + nb128;

  const int slot   = single_meta[1 + idx];
  const int exp_id = single_meta[129 + idx];
  const int a_row  = slot / top_k;

  const uint16_t* B_base   = is_u ? B_u   : B_g;
  void*           C_base   = is_u ? C_u   : C_g;
  const half*     suh_base = is_u ? suh_u : suh_g;
  const half*     svh_base = is_u ? svh_u : svh_g;

  const half*     A   = A_base + (size_t)a_row * size_k;
  const uint32_t* B32 = reinterpret_cast<const uint32_t*>(B_base + (size_t)exp_id * stride_b_u16);
  void*           C   = c_fp32
      ? (void*)((float*)C_base + (size_t)slot * size_n)
      : (void*)((half*)C_base  + (size_t)slot * size_n);
  const half*     suh = suh_base + (size_t)exp_id * size_k;
  const half*     svh = svh_base + (size_t)exp_id * size_n;

  const int max_kc = ((size_k >> 7) + ksplit - 1) / ksplit;
  extern __shared__ uint32_t smem[];
  float* sh_ah = reinterpret_cast<float*>(smem);
  uint32_t* sh_extra = smem + max_kc * 128;

  moe_gemv_single_body<bits, c_fp32>(
      A, B32, C, suh, svh, ws, size_k, size_n, nb128, g_tile, 2 * per_mat_tiles,
      slice, ksplit, sh_ah, sh_extra);
}

#define INST_Q36_MOE_GEMV(B) \
  template __global__ void q36_moe_gemv_m1_kernel<B, false>( \
    const half*, const uint16_t*, void*, const int32_t*, const half*, const half*, int*, uint64_t, int, int, int, int, int); \
  template __global__ void q36_moe_gemv_m1_kernel<B, true>( \
    const half*, const uint16_t*, void*, const int32_t*, const half*, const half*, int*, uint64_t, int, int, int, int, int); \
  template __global__ void q36_moe_gemv_single_kernel<B, false>( \
    const half*, const uint16_t*, void*, const int32_t*, const half*, const half*, int*, uint64_t, int, int, int, int, int, int); \
  template __global__ void q36_moe_gemv_single_kernel<B, true>( \
    const half*, const uint16_t*, void*, const int32_t*, const half*, const half*, int*, uint64_t, int, int, int, int, int, int); \
  template __global__ void q36_moe_gemv_m1_gu_dual_kernel<B, false>( \
    const half*, const uint16_t*, const uint16_t*, void*, void*, const int32_t*, const half*, const half*, const half*, const half*, int*, uint64_t, int, int, int, int); \
  template __global__ void q36_moe_gemv_single_gu_dual_kernel<B, false>( \
    const half*, const uint16_t*, const uint16_t*, void*, void*, const int32_t*, const half*, const half*, const half*, const half*, int*, uint64_t, int, int, int, int, int);

INST_Q36_MOE_GEMV(3)
INST_Q36_MOE_GEMV(4)

// 6. Wave 4 Fused SwiGLU(A_g, A_u) + M=1 MoE Down Projection (eliminates 38 SwiGLU launches/barriers!)
__device__ __forceinline__ float stage_all_had_swiglu(
    const half* __restrict__ Ag,
    const half* __restrict__ Au,
    const half* __restrict__ suh,
    float* __restrict__ sh_ah,
    float* __restrict__ sh_wsum,
    int kc0,
    int nchunks,
    int warp,
    int lane)
{
  auto swiglu_f = [](float g, float u) -> float {
    return (g / (1.0f + expf(-g))) * u;
  };
  float lsum = 0.0f;
  for (int ch = warp; ch < nchunks; ch += 4) {
    const int base = (kc0 + ch) * 128 + (lane << 2);
    const uint2 gv = *(const uint2*)(Ag + base);
    const uint2 uv = *(const uint2*)(Au + base);
    const uint2 sv = *(const uint2*)(suh + base);
    const half2 g0 = *reinterpret_cast<const half2*>(&gv.x), g1 = *reinterpret_cast<const half2*>(&gv.y);
    const half2 u0 = *reinterpret_cast<const half2*>(&uv.x), u1 = *reinterpret_cast<const half2*>(&uv.y);
    const half2 s0 = *reinterpret_cast<const half2*>(&sv.x), s1 = *reinterpret_cast<const half2*>(&sv.y);
    float v0 = swiglu_f(__low2float(g0),  __low2float(u0))  * __low2float(s0);
    float v1 = swiglu_f(__high2float(g0), __high2float(u0)) * __high2float(s0);
    float v2 = swiglu_f(__low2float(g1),  __low2float(u1))  * __low2float(s1);
    float v3 = swiglu_f(__high2float(g1), __high2float(u1)) * __high2float(s1);
    had128_reg(v0, v1, v2, v3, lane);
    lsum += v0 + v1 + v2 + v3;
    *(float4*)(sh_ah + (ch << 7) + (lane << 2)) = make_float4(v0, v1, v2, v3);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, o);
  if (lane == 0) sh_wsum[warp] = lsum;
  __syncthreads();
  float tot = sh_wsum[0] + sh_wsum[1] + sh_wsum[2] + sh_wsum[3];
  __syncthreads();
  return tot;
}

extern "C" __global__ __launch_bounds__(THREADS, 4)
void lfm25_moe_gemv_m1_swiglu_down_4b_f32(
    const half*     __restrict__ Ag_base,
    const half*     __restrict__ Au_base,
    const uint16_t* __restrict__ B_base,
    void*           __restrict__ C_base,
    const int32_t*  __restrict__ topk_ids,
    const half*     __restrict__ suh_base,
    const half*     __restrict__ svh_base,
    int*            __restrict__ ws,
    uint64_t stride_b_u16,
    int top_k,
    int size_k,
    int size_n,
    int ksplit)
{
  constexpr int bits = 4;
  constexpr int TWORDS = 8 * bits;
  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int nb128_total = size_n >> 7;
  const int total_g_tiles = top_k * nb128_total;
  const int slice  = blockIdx.x / total_g_tiles;
  const int g_tile = blockIdx.x % total_g_tiles;
  const int slot   = g_tile / nb128_total;
  const int nb128  = g_tile % nb128_total;
  const int exp_id = topk_ids[slot];

  const half*     Ag  = Ag_base + (size_t)slot * size_k;
  const half*     Au  = Au_base + (size_t)slot * size_k;
  const uint32_t* B32 = reinterpret_cast<const uint32_t*>(B_base + (size_t)exp_id * stride_b_u16);
  void*           C   = (void*)((float*)C_base + (size_t)slot * size_n);
  const half*     suh = suh_base + (size_t)exp_id * size_k;
  const half*     svh = svh_base + (size_t)exp_id * size_n;

  const int kchunks_total = size_k >> 7;
  const int kc0 = (kchunks_total * slice) / ksplit;
  const int kc1 = (kchunks_total * (slice + 1)) / ksplit;
  const int nchunks = kc1 - kc0;
  if (nchunks <= 0) return;

  const int max_kc = (kchunks_total + ksplit - 1) / ksplit;
  extern __shared__ uint32_t smem[];
  float* sh_ah = reinterpret_cast<float*>(smem);
  uint32_t* sh_extra = smem + max_kc * 128;

  const float sum_a = stage_all_had_swiglu(Ag, Au, suh, sh_ah, reinterpret_cast<float*>(sh_extra), kc0, nchunks, warp, lane);
  const float aff = K_RESID * sum_a;
  const size_t row_stride = (size_t)(size_n >> 4) * TWORDS;

  float* sh_red = reinterpret_cast<float*>(sh_extra);
  gemv_4tile_accum_full<bits>(B32, row_stride, sh_ah, sh_red, kc0 << 3, nchunks << 3, nb128, warp, lane);
  __syncthreads();
  const float val = fmaf(K_INV, sh_red[tid] + sh_red[128 + tid], aff);
  if (ksplit == 1) {
    sh_ah[tid] = val;
    __syncthreads();
    if (warp == 0) store_had128_out<true>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane);
    return;
  }
  int* counters = ws;
  float* partials = (float*)(ws + COUNTERS_CAP);
  partials[(size_t)(slice * total_g_tiles + g_tile) * 128 + tid] = val;
  __threadfence();
  __syncthreads();
  if (tid == 0) ((int*)sh_ah)[0] = (atomicAdd(&counters[g_tile], 1) == ksplit - 1) ? 1 : 0;
  __syncthreads();
  const int is_last = ((int*)sh_ah)[0];
  __syncthreads();
  if (is_last) {
    float s = 0.0f;
    for (int sl = 0; sl < ksplit; ++sl)
      s += __ldcg(partials + (size_t)(sl * total_g_tiles + g_tile) * 128 + tid);
    sh_ah[tid] = s;
    __syncthreads();
    if (warp == 0) {
      store_had128_out<true>(sh_ah, svh, C, nb128 * 128 + lane * 4, lane);
      if (lane == 0) counters[g_tile] = 0;
    }
  }
}

// 7. Wave 4 Fused 3-Projection (Q + K + V) M=1 4-bit EXL3 GEMV (eliminates 20 launches/barriers!)
//    Grid: (tot_tiles * ksplit, 1, 1), Block: (128, 1, 1)
//    tot_tiles = (N0 + N1 + N2) / 128 (e.g. 16 + 4 + 4 = 24 tiles x ks=4 = 96 CTAs!)
extern "C" __global__ __launch_bounds__(THREADS, 4)
void lfm25_dense_qkv_m1_4b_f16(
    const half*     __restrict__ A,
    const uint16_t* __restrict__ B0, void* __restrict__ C0, const half* __restrict__ suh0, const half* __restrict__ svh0, int N0,
    const uint16_t* __restrict__ B1, void* __restrict__ C1, const half* __restrict__ suh1, const half* __restrict__ svh1, int N1,
    const uint16_t* __restrict__ B2, void* __restrict__ C2, const half* __restrict__ suh2, const half* __restrict__ svh2, int N2,
    int*            __restrict__ ws,
    int size_k,
    int ksplit)
{
  const int t0 = N0 >> 7;
  const int t1 = N1 >> 7;
  const int t2 = N2 >> 7;
  const int total_g_tiles = t0 + t1 + t2;
  const int slice  = blockIdx.x / total_g_tiles;
  const int g_tile = blockIdx.x % total_g_tiles;

  const uint32_t* B32;
  void* C;
  const half* suh;
  const half* svh;
  int size_n, nb128;
  if (g_tile < t0) {
    B32 = reinterpret_cast<const uint32_t*>(B0); C = C0; suh = suh0; svh = svh0; size_n = N0; nb128 = g_tile;
  } else if (g_tile < t0 + t1) {
    B32 = reinterpret_cast<const uint32_t*>(B1); C = C1; suh = suh1; svh = svh1; size_n = N1; nb128 = g_tile - t0;
  } else {
    B32 = reinterpret_cast<const uint32_t*>(B2); C = C2; suh = suh2; svh = svh2; size_n = N2; nb128 = g_tile - t0 - t1;
  }

  const int max_kc = ((size_k >> 7) + ksplit - 1) / ksplit;
  extern __shared__ uint32_t smem[];
  float* sh_ah = reinterpret_cast<float*>(smem);
  uint32_t* sh_extra = smem + max_kc * 128;

  moe_gemv_single_body<4, false>(
      A, B32, C, suh, svh, ws, size_k, size_n, nb128, g_tile, total_g_tiles,
      slice, ksplit, sh_ah, sh_extra);
}

} // namespace q36_moe_gemv_ns
