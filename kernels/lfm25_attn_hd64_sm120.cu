// lfm25_attn_hd64_sm120.cu - Blackwell sm_120 Zero-Spill HD=64 (NQ=32, NKV=8, GQA=4)
//   - Split-KV FlashDecoding (M=1..8) for BOTH Q8_0 (1.29 GiB @ 131K) and FP16 (2.50 GiB @ 131K)
//   - Tensor-Core (m16n8k16) Causal FlashAttention Prefill (M=16..256) for BOTH Q8_0 and FP16
// Zero stack frame, zero spill on sm_120.

#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

static constexpr int HD     = 64;
static constexpr int NQ     = 32;
static constexpr int NKV    = 8;
static constexpr int GQA    = 4;
static constexpr int PGSZ   = 32;
static constexpr float SCALE = 0.125f; // 1 / sqrt(64)

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// 1A. Split-KV FlashDecoding (Q8_0 Paged KV, HD=64, GQA=4)
// Grid: (n_splits, 8, M), Block: (128, 1, 1) -> 4 warps (1 warp per Q head in GQA group!)
// Within each warp (32 lanes): 4 sub-warps of 8 lanes (sub=0..3, sl=0..7).
// Each lane holds 8 dims of Q (sl*8 .. sl*8+7) and accumulates 8 dims of O!
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void lfm25_attn_decode_split_q8(
    const half*    __restrict__ q_in,       // [M, 32, 64]
    const int8_t*  __restrict__ k_cache_q,  // [max_pages, 8, 32, 64]
    const half*    __restrict__ k_cache_s,  // [max_pages, 8, 32]
    const int8_t*  __restrict__ v_cache_q,  // [max_pages, 8, 32, 64]
    const half*    __restrict__ v_cache_s,  // [max_pages, 8, 32]
    const int32_t* __restrict__ page_table, // [max_pages]
    const int32_t* __restrict__ d_pos,      // scalar pos_base (kv_len = pos_base + m + 1)
    float*         __restrict__ part_m,     // [M, 32, n_splits]
    float*         __restrict__ part_l,     // [M, 32, n_splits]
    float*         __restrict__ part_o,     // [M, 32, n_splits, 64]
    int n_splits)
{
  // SMEM: K_q [32][64] (2048 B) + V_q [32][64] (2048 B) + scales (128 B) + merge buf (4096 B)
  // Reuse K/V SMEM for final 4-subwarp merge -> total ONLY 4352 B!
  __shared__ union {
    struct {
      int8_t k[32][64];
      int8_t v[32][64];
      float  ks[32];
      float  vs[32];
    } kv;
    struct {
      float o[4][4][64]; // [warp][sub][64] = 4096 B
      float m[4][4];
      float l[4][4];
    } mg;
  } smem;

  const int sp  = blockIdx.x;
  const int kvh = blockIdx.y;
  const int m   = blockIdx.z;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int sub  = lane >> 3; // 0..3
  const int sl   = lane & 7;  // 0..7
  const int qh   = kvh * GQA + wid;

  const int kv_len = (*d_pos) + m + 1;
  const int n_pages = (kv_len + 31) >> 5;
  const int p_per = (n_pages + n_splits - 1) / n_splits;
  const int p_start = sp * p_per;
  const int p_end   = min(n_pages, p_start + p_per);

  const size_t part_idx = ((size_t)m * NQ + qh) * n_splits + sp;
  if (p_start >= p_end) {
    if (lane == 0) {
      part_m[part_idx] = -1e30f;
      part_l[part_idx] = 0.0f;
    }
    return;
  }

  // Load 8 dims of Q into registers (pre-scaled by 1/sqrt(64))
  const half* q_ptr = q_in + ((size_t)m * NQ + qh) * HD + sl * 8;
  float q0 = __half2float(q_ptr[0]) * SCALE;
  float q1 = __half2float(q_ptr[1]) * SCALE;
  float q2 = __half2float(q_ptr[2]) * SCALE;
  float q3 = __half2float(q_ptr[3]) * SCALE;
  float q4 = __half2float(q_ptr[4]) * SCALE;
  float q5 = __half2float(q_ptr[5]) * SCALE;
  float q6 = __half2float(q_ptr[6]) * SCALE;
  float q7 = __half2float(q_ptr[7]) * SCALE;

  float m_sub = -1e30f;
  float l_sub = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  for (int pi = p_start; pi < p_end; ++pi) {
    const int pg = page_table[pi];
    const size_t base_q = ((size_t)pg * NKV + kvh) * (PGSZ * HD);
    const size_t base_s = ((size_t)pg * NKV + kvh) * PGSZ;

    // 128 threads x 16 B = 2048 B = entire 32x64 page in ONE int4 load!
    reinterpret_cast<int4*>(&smem.kv.k[0][0])[tid] =
        __ldg(reinterpret_cast<const int4*>(k_cache_q + base_q) + tid);
    reinterpret_cast<int4*>(&smem.kv.v[0][0])[tid] =
        __ldg(reinterpret_cast<const int4*>(v_cache_q + base_q) + tid);
    if (tid < 32) {
      smem.kv.ks[tid] = __half2float(__ldg(k_cache_s + base_s + tid));
      smem.kv.vs[tid] = __half2float(__ldg(v_cache_s + base_s + tid));
    }
    __syncthreads();

    const int pg_tok0 = pi << 5;
    const int valid_toks = min(32, kv_len - pg_tok0);

    for (int tb = 0; tb < valid_toks; tb += 4) {
      const bool ok = (tb + sub) < valid_toks;
      const int tok = ok ? (tb + sub) : 0;
      const int8_t* kp = &smem.kv.k[tok][sl * 8];
      float dot = fmaf(q0, (float)kp[0],
                  fmaf(q1, (float)kp[1],
                  fmaf(q2, (float)kp[2],
                  fmaf(q3, (float)kp[3],
                  fmaf(q4, (float)kp[4],
                  fmaf(q5, (float)kp[5],
                  fmaf(q6, (float)kp[6], q7 * (float)kp[7])))))));
      dot += __shfl_xor_sync(0xffffffffu, dot, 1);
      dot += __shfl_xor_sync(0xffffffffu, dot, 2);
      dot += __shfl_xor_sync(0xffffffffu, dot, 4);
      if (ok) {
        const float sc = dot * smem.kv.ks[tok];
        const float m_new = fmaxf(m_sub, sc);
        const float alpha = expf(m_sub - m_new);
        const float p_val = expf(sc - m_new);
        const float pv    = p_val * smem.kv.vs[tok];
        m_sub = m_new;
        l_sub = fmaf(l_sub, alpha, p_val);

        const int8_t* vp = &smem.kv.v[tok][sl * 8];
        a0 = fmaf(a0, alpha, pv * (float)vp[0]);
        a1 = fmaf(a1, alpha, pv * (float)vp[1]);
        a2 = fmaf(a2, alpha, pv * (float)vp[2]);
        a3 = fmaf(a3, alpha, pv * (float)vp[3]);
        a4 = fmaf(a4, alpha, pv * (float)vp[4]);
        a5 = fmaf(a5, alpha, pv * (float)vp[5]);
        a6 = fmaf(a6, alpha, pv * (float)vp[6]);
        a7 = fmaf(a7, alpha, pv * (float)vp[7]);
      }
    }
    __syncthreads();
  }

  // Merge the 4 sub-warps per warp using union SMEM
  float* mo = &smem.mg.o[wid][sub][sl * 8];
  mo[0] = a0; mo[1] = a1; mo[2] = a2; mo[3] = a3;
  mo[4] = a4; mo[5] = a5; mo[6] = a6; mo[7] = a7;
  if (sl == 0) {
    smem.mg.m[wid][sub] = m_sub;
    smem.mg.l[wid][sub] = l_sub;
  }
  __syncwarp();

  float gm = fmaxf(fmaxf(smem.mg.m[wid][0], smem.mg.m[wid][1]),
                   fmaxf(smem.mg.m[wid][2], smem.mg.m[wid][3]));
  float w0 = (smem.mg.l[wid][0] > 0.0f) ? expf(smem.mg.m[wid][0] - gm) : 0.0f;
  float w1 = (smem.mg.l[wid][1] > 0.0f) ? expf(smem.mg.m[wid][1] - gm) : 0.0f;
  float w2 = (smem.mg.l[wid][2] > 0.0f) ? expf(smem.mg.m[wid][2] - gm) : 0.0f;
  float w3 = (smem.mg.l[wid][3] > 0.0f) ? expf(smem.mg.m[wid][3] - gm) : 0.0f;
  float gl = w0 * smem.mg.l[wid][0] + w1 * smem.mg.l[wid][1]
           + w2 * smem.mg.l[wid][2] + w3 * smem.mg.l[wid][3];

  if (lane == 0) {
    part_m[part_idx] = gm;
    part_l[part_idx] = gl;
  }
  // 32 lanes write 64 floats (2 floats/lane)
  float* out_o = part_o + part_idx * HD;
  for (int k = 0; k < 2; ++k) {
    int d = lane + k * 32;
    out_o[d] = w0 * smem.mg.o[wid][0][d] + w1 * smem.mg.o[wid][1][d]
             + w2 * smem.mg.o[wid][2][d] + w3 * smem.mg.o[wid][3][d];
  }
}

// ============================================================================
// 1B. Split-KV FlashDecoding (FP16 Paged KV, HD=64, GQA=4 — 100% lossless!)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void lfm25_attn_decode_split_fp16(
    const half*    __restrict__ q_in,        // [M, 32, 64]
    const half*    __restrict__ k_cache_f16, // [max_pages, 8, 32, 64]
    const half*    __restrict__ v_cache_f16, // [max_pages, 8, 32, 64]
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_pos,
    float*         __restrict__ part_m,
    float*         __restrict__ part_l,
    float*         __restrict__ part_o,
    int n_splits)
{
  __shared__ union {
    struct {
      half k[32][64]; // 4096 B
      half v[32][64]; // 4096 B
    } kv;
    struct {
      float o[4][4][64]; // 4096 B
      float m[4][4];
      float l[4][4];
    } mg;
  } smem;

  const int sp  = blockIdx.x;
  const int kvh = blockIdx.y;
  const int m   = blockIdx.z;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int sub  = lane >> 3;
  const int sl   = lane & 7;
  const int qh   = kvh * GQA + wid;

  const int kv_len = (*d_pos) + m + 1;
  const int n_pages = (kv_len + 31) >> 5;
  const int p_per = (n_pages + n_splits - 1) / n_splits;
  const int p_start = sp * p_per;
  const int p_end   = min(n_pages, p_start + p_per);

  const size_t part_idx = ((size_t)m * NQ + qh) * n_splits + sp;
  if (p_start >= p_end) {
    if (lane == 0) {
      part_m[part_idx] = -1e30f;
      part_l[part_idx] = 0.0f;
    }
    return;
  }

  const half* q_ptr = q_in + ((size_t)m * NQ + qh) * HD + sl * 8;
  float q0 = __half2float(q_ptr[0]) * SCALE;
  float q1 = __half2float(q_ptr[1]) * SCALE;
  float q2 = __half2float(q_ptr[2]) * SCALE;
  float q3 = __half2float(q_ptr[3]) * SCALE;
  float q4 = __half2float(q_ptr[4]) * SCALE;
  float q5 = __half2float(q_ptr[5]) * SCALE;
  float q6 = __half2float(q_ptr[6]) * SCALE;
  float q7 = __half2float(q_ptr[7]) * SCALE;

  float m_sub = -1e30f;
  float l_sub = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

  for (int pi = p_start; pi < p_end; ++pi) {
    const int pg = page_table[pi];
    const size_t base = ((size_t)pg * NKV + kvh) * (PGSZ * HD);

    // 4096 B = 256 x int4 = 2 int4 loads per thread!
    const int4* kg = reinterpret_cast<const int4*>(k_cache_f16 + base);
    const int4* vg = reinterpret_cast<const int4*>(v_cache_f16 + base);
    int4* ks = reinterpret_cast<int4*>(&smem.kv.k[0][0]);
    int4* vs = reinterpret_cast<int4*>(&smem.kv.v[0][0]);
    ks[tid]       = __ldg(kg + tid);
    ks[tid + 128] = __ldg(kg + tid + 128);
    vs[tid]       = __ldg(vg + tid);
    vs[tid + 128] = __ldg(vg + tid + 128);
    __syncthreads();

    const int pg_tok0 = pi << 5;
    const int valid_toks = min(32, kv_len - pg_tok0);

    for (int tb = 0; tb < valid_toks; tb += 4) {
      const bool ok = (tb + sub) < valid_toks;
      const int tok = ok ? (tb + sub) : 0;
      const half* kp = &smem.kv.k[tok][sl * 8];
      float dot = fmaf(q0, __half2float(kp[0]),
                  fmaf(q1, __half2float(kp[1]),
                  fmaf(q2, __half2float(kp[2]),
                  fmaf(q3, __half2float(kp[3]),
                  fmaf(q4, __half2float(kp[4]),
                  fmaf(q5, __half2float(kp[5]),
                  fmaf(q6, __half2float(kp[6]), q7 * __half2float(kp[7]))))))));
      dot += __shfl_xor_sync(0xffffffffu, dot, 1);
      dot += __shfl_xor_sync(0xffffffffu, dot, 2);
      dot += __shfl_xor_sync(0xffffffffu, dot, 4);
      if (ok) {
        const float m_new = fmaxf(m_sub, dot);
        const float alpha = expf(m_sub - m_new);
        const float p_val = expf(dot - m_new);
        m_sub = m_new;
        l_sub = fmaf(l_sub, alpha, p_val);

        const half* vp = &smem.kv.v[tok][sl * 8];
        a0 = fmaf(a0, alpha, p_val * __half2float(vp[0]));
        a1 = fmaf(a1, alpha, p_val * __half2float(vp[1]));
        a2 = fmaf(a2, alpha, p_val * __half2float(vp[2]));
        a3 = fmaf(a3, alpha, p_val * __half2float(vp[3]));
        a4 = fmaf(a4, alpha, p_val * __half2float(vp[4]));
        a5 = fmaf(a5, alpha, p_val * __half2float(vp[5]));
        a6 = fmaf(a6, alpha, p_val * __half2float(vp[6]));
        a7 = fmaf(a7, alpha, p_val * __half2float(vp[7]));
      }
    }
    __syncthreads();
  }

  float* mo = &smem.mg.o[wid][sub][sl * 8];
  mo[0] = a0; mo[1] = a1; mo[2] = a2; mo[3] = a3;
  mo[4] = a4; mo[5] = a5; mo[6] = a6; mo[7] = a7;
  if (sl == 0) {
    smem.mg.m[wid][sub] = m_sub;
    smem.mg.l[wid][sub] = l_sub;
  }
  __syncwarp();

  float gm = fmaxf(fmaxf(smem.mg.m[wid][0], smem.mg.m[wid][1]),
                   fmaxf(smem.mg.m[wid][2], smem.mg.m[wid][3]));
  float w0 = (smem.mg.l[wid][0] > 0.0f) ? expf(smem.mg.m[wid][0] - gm) : 0.0f;
  float w1 = (smem.mg.l[wid][1] > 0.0f) ? expf(smem.mg.m[wid][1] - gm) : 0.0f;
  float w2 = (smem.mg.l[wid][2] > 0.0f) ? expf(smem.mg.m[wid][2] - gm) : 0.0f;
  float w3 = (smem.mg.l[wid][3] > 0.0f) ? expf(smem.mg.m[wid][3] - gm) : 0.0f;
  float gl = w0 * smem.mg.l[wid][0] + w1 * smem.mg.l[wid][1]
           + w2 * smem.mg.l[wid][2] + w3 * smem.mg.l[wid][3];

  if (lane == 0) {
    part_m[part_idx] = gm;
    part_l[part_idx] = gl;
  }
  float* out_o = part_o + part_idx * HD;
  for (int k = 0; k < 2; ++k) {
    int d = lane + k * 32;
    out_o[d] = w0 * smem.mg.o[wid][0][d] + w1 * smem.mg.o[wid][1][d]
             + w2 * smem.mg.o[wid][2][d] + w3 * smem.mg.o[wid][3][d];
  }
}

// ============================================================================
// 2. Split-KV FlashDecoding Reducer -> FP16 [M, 32, 64]
// Grid: (32, M, 1), Block: (64, 1, 1) (1 thread per head dim!)
// ============================================================================
extern "C" __global__ void lfm25_attn_decode_reduce(
    const float* __restrict__ part_m,  // [M, 32, n_splits]
    const float* __restrict__ part_l,  // [M, 32, n_splits]
    const float* __restrict__ part_o,  // [M, 32, n_splits, 64]
    half*        __restrict__ out_f16, // [M, 32, 64]
    int n_splits)
{
  const int qh = blockIdx.x;
  const int m  = blockIdx.y;
  const int d  = threadIdx.x; // 0..63

  const size_t base = ((size_t)m * NQ + qh) * n_splits;
  float gm = -1e30f;
  for (int s = 0; s < n_splits; ++s) {
    float ms = part_m[base + s];
    if (part_l[base + s] > 0.0f && ms > gm) gm = ms;
  }
  float gl = 0.0f;
  float acc = 0.0f;
  for (int s = 0; s < n_splits; ++s) {
    float ls = part_l[base + s];
    if (ls > 0.0f) {
      float w = expf(part_m[base + s] - gm);
      gl  = fmaf(ls, w, gl);
      acc = fmaf(part_o[(base + s) * HD + d], w, acc);
    }
  }
  out_f16[((size_t)m * NQ + qh) * HD + d] = __float2half((gl > 0.0f) ? (acc / gl) : 0.0f);
}

// ============================================================================
// 3. Wave 2 GQA-4 Shared-KV Tensor-Core Causal FlashAttention Prefill
//    (Br=16, Bc=32, HD=64, NQ=32, NKV=8 -> 4x FEWER KV DRAM reads & dequants!)
//    Grid: (ceil(M / 16), 8 /* NKV */, 1), Block: (128, 1, 1) (4 warps = 4 Q heads!)
//    - Q[16][64] held 100% in registers (16 u32/thread, pre-scaled by 1/sqrt(64))!
//    - S[16][32] & P[16][32] held 100% in registers (zero SMEM, zero softmax barriers)!
//    - Only 4.6 KiB SMEM (sh_kv[32][72]) shared across all 4 GQA Q heads!
//    Zero stack frame, zero spill on sm_120.
// ============================================================================
template <bool IS_Q8>
__device__ __forceinline__ void prefill_hd64_body(
    const half*    __restrict__ q_in,
    const void*    __restrict__ k_cache,
    const half*    __restrict__ k_scales,
    const void*    __restrict__ v_cache,
    const half*    __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_pos,
    half*          __restrict__ out_f16,
    int M)
{
  __shared__ half sh_kv[32][72]; // 4,608 B ONLY! Shared by all 4 GQA Q heads!

  const int q_blk = blockIdx.x * 16;
  const int kvh   = blockIdx.y; // 0..7
  const int tid   = threadIdx.x;
  const int wid   = tid >> 5;   // 0..3 -> Q head offset within GQA group!
  const int lane  = tid & 31;
  const int gid   = lane >> 2;  // 0..7 (MMA row group)
  const int gth   = lane & 3;   // 0..3 (MMA col pair)
  const int qh    = kvh * GQA + wid;

  const int pos_base  = *d_pos;
  const int r_lo      = q_blk + gid;
  const int r_hi      = q_blk + gid + 8;
  const int qpos_lo   = pos_base + r_lo;
  const int qpos_hi   = pos_base + r_hi;
  const int max_q_pos = pos_base + min(M - 1, q_blk + 15);
  const int n_pages   = (max_q_pos + 32) >> 5;

  // Load Q[16][64] for this warp's Q head directly into 16 u32 MMA A-fragment registers!
  // Pre-scaled by SCALE = 0.125f so S = Q_scaled @ K^T needs zero post-multiply.
  uint32_t qr0[4], qr1[4], qr2[4], qr3[4];
  const half* q_lo_p = (r_lo < M) ? (q_in + ((size_t)r_lo * NQ + qh) * HD) : nullptr;
  const half* q_hi_p = (r_hi < M) ? (q_in + ((size_t)r_hi * NQ + qh) * HD) : nullptr;

  auto pack_scaled_h2 = [](const half* p, int c) -> uint32_t {
    if (!p) return 0u;
    half h0 = __float2half(__half2float(__ldg(p + c))     * SCALE);
    half h1 = __float2half(__half2float(__ldg(p + c + 1)) * SCALE);
    return (uint32_t)__half_as_ushort(h0) | ((uint32_t)__half_as_ushort(h1) << 16);
  };

  #pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    const int k = kb * 16;
    qr0[kb] = pack_scaled_h2(q_lo_p, k + gth * 2);
    qr1[kb] = pack_scaled_h2(q_hi_p, k + gth * 2);
    qr2[kb] = pack_scaled_h2(q_lo_p, k + 8 + gth * 2);
    qr3[kb] = pack_scaled_h2(q_hi_p, k + 8 + gth * 2);
  }

  // Output O[16][64] accumulators in registers (8 tiles of N=8 -> 32 floats)
  float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};
  float m_lo = -1e30f, m_hi = -1e30f;
  float l_lo = 0.0f,   l_hi = 0.0f;

  for (int pi = 0; pi < n_pages; ++pi) {
    const int pg = page_table[pi];
    const int pg_tok0 = pi << 5;
    const size_t base = ((size_t)pg * NKV + kvh) * (PGSZ * HD);

    // 1) All 4 warps cooperatively load K page [32][64] ONCE into sh_kv[32][72]
    if constexpr (IS_Q8) {
      const int8_t* kp = reinterpret_cast<const int8_t*>(k_cache) + base;
      const half* ksp  = k_scales + ((size_t)pg * NKV + kvh) * PGSZ;
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        int i = tid + it * 128; // 0..511 (32 toks x 16 groups of 4)
        int t = i >> 4;
        int c = (i & 15) << 2;
        float sc = __half2float(__ldg(ksp + t));
        uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(kp + t * HD + c));
        int8_t b0 = (int8_t)(w & 0xffu);
        int8_t b1 = (int8_t)((w >> 8) & 0xffu);
        int8_t b2 = (int8_t)((w >> 16) & 0xffu);
        int8_t b3 = (int8_t)((w >> 24) & 0xffu);
        sh_kv[t][c + 0] = __float2half((float)b0 * sc);
        sh_kv[t][c + 1] = __float2half((float)b1 * sc);
        sh_kv[t][c + 2] = __float2half((float)b2 * sc);
        sh_kv[t][c + 3] = __float2half((float)b3 * sc);
      }
    } else {
      const half* kp = reinterpret_cast<const half*>(k_cache) + base;
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        int i = tid + it * 128;
        int t = i >> 4;
        int c = (i & 15) << 2;
        *reinterpret_cast<uint2*>(&sh_kv[t][c]) = __ldg(reinterpret_cast<const uint2*>(kp + t * HD + c));
      }
    }
    __syncthreads();

    // 2) S[16][32] = Q[16][64] @ K[32][64]^T -> 4 m16n8k16 tiles, 100% in registers!
    float s0[4] = {0}, s1[4] = {0}, s2[4] = {0}, s3[4] = {0};
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      int n_row = nt * 8 + gid;
      #pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const int k = kb * 16;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_kv[n_row][k + gth * 2]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_kv[n_row][k + 8 + gth * 2]);
        mma_m16n8k16_f32_f16(s0[nt], s1[nt], s2[nt], s3[nt], qr0[kb], qr1[kb], qr2[kb], qr3[kb], b0, b1);
      }
      const int kpos0 = pg_tok0 + nt * 8 + gth * 2;
      const int kpos1 = kpos0 + 1;
      if (kpos0 > qpos_lo) s0[nt] = -1e30f;
      if (kpos1 > qpos_lo) s1[nt] = -1e30f;
      if (kpos0 > qpos_hi) s2[nt] = -1e30f;
      if (kpos1 > qpos_hi) s3[nt] = -1e30f;
    }

    // 3) In-register Online Softmax + Direct Packing into MMA A-fragments! (ZERO SMEM, ZERO barriers!)
    float rm_lo = fmaxf(fmaxf(fmaxf(s0[0], s1[0]), fmaxf(s0[1], s1[1])),
                        fmaxf(fmaxf(s0[2], s1[2]), fmaxf(s0[3], s1[3])));
    float rm_hi = fmaxf(fmaxf(fmaxf(s2[0], s3[0]), fmaxf(s2[1], s3[1])),
                        fmaxf(fmaxf(s2[2], s3[2]), fmaxf(s2[3], s3[3])));
    rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xffffffffu, rm_lo, 1));
    rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xffffffffu, rm_lo, 2));
    rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xffffffffu, rm_hi, 1));
    rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xffffffffu, rm_hi, 2));

    const float m_new_lo = fmaxf(m_lo, rm_lo);
    const float m_new_hi = fmaxf(m_hi, rm_hi);
    const float al_lo = (m_lo > -1e29f) ? expf(m_lo - m_new_lo) : 0.0f;
    const float al_hi = (m_hi > -1e29f) ? expf(m_hi - m_new_hi) : 0.0f;
    m_lo = m_new_lo;
    m_hi = m_new_hi;

    float rl_lo = 0.0f, rl_hi = 0.0f;
    uint32_t pa0[2], pa1[2], pa2[2], pa3[2];
    #pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      int t0 = kp * 2;
      int t1 = kp * 2 + 1;
      float p00 = (s0[t0] > -1e29f) ? expf(s0[t0] - m_lo) : 0.0f;
      float p01 = (s1[t0] > -1e29f) ? expf(s1[t0] - m_lo) : 0.0f;
      float p02 = (s2[t0] > -1e29f) ? expf(s2[t0] - m_hi) : 0.0f;
      float p03 = (s3[t0] > -1e29f) ? expf(s3[t0] - m_hi) : 0.0f;
      float p10 = (s0[t1] > -1e29f) ? expf(s0[t1] - m_lo) : 0.0f;
      float p11 = (s1[t1] > -1e29f) ? expf(s1[t1] - m_lo) : 0.0f;
      float p12 = (s2[t1] > -1e29f) ? expf(s2[t1] - m_hi) : 0.0f;
      float p13 = (s3[t1] > -1e29f) ? expf(s3[t1] - m_hi) : 0.0f;
      rl_lo += p00 + p01 + p10 + p11;
      rl_hi += p02 + p03 + p12 + p13;
      pa0[kp] = (uint32_t)__half_as_ushort(__float2half(p00)) | ((uint32_t)__half_as_ushort(__float2half(p01)) << 16);
      pa1[kp] = (uint32_t)__half_as_ushort(__float2half(p02)) | ((uint32_t)__half_as_ushort(__float2half(p03)) << 16);
      pa2[kp] = (uint32_t)__half_as_ushort(__float2half(p10)) | ((uint32_t)__half_as_ushort(__float2half(p11)) << 16);
      pa3[kp] = (uint32_t)__half_as_ushort(__float2half(p12)) | ((uint32_t)__half_as_ushort(__float2half(p13)) << 16);
    }
    rl_lo += __shfl_xor_sync(0xffffffffu, rl_lo, 1);
    rl_lo += __shfl_xor_sync(0xffffffffu, rl_lo, 2);
    rl_hi += __shfl_xor_sync(0xffffffffu, rl_hi, 1);
    rl_hi += __shfl_xor_sync(0xffffffffu, rl_hi, 2);
    l_lo = fmaf(l_lo, al_lo, rl_lo);
    l_hi = fmaf(l_hi, al_hi, rl_hi);

    // 4) Load V page [32][64] ONCE into sh_kv[32][72] (all warps done reading K!)
    __syncthreads();
    if constexpr (IS_Q8) {
      const int8_t* vp = reinterpret_cast<const int8_t*>(v_cache) + base;
      const half* vsp  = v_scales + ((size_t)pg * NKV + kvh) * PGSZ;
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        int i = tid + it * 128;
        int t = i >> 4;
        int c = (i & 15) << 2;
        float sc = __half2float(__ldg(vsp + t));
        uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(vp + t * HD + c));
        int8_t b0 = (int8_t)(w & 0xffu);
        int8_t b1 = (int8_t)((w >> 8) & 0xffu);
        int8_t b2 = (int8_t)((w >> 16) & 0xffu);
        int8_t b3 = (int8_t)((w >> 24) & 0xffu);
        sh_kv[t][c + 0] = __float2half((float)b0 * sc);
        sh_kv[t][c + 1] = __float2half((float)b1 * sc);
        sh_kv[t][c + 2] = __float2half((float)b2 * sc);
        sh_kv[t][c + 3] = __float2half((float)b3 * sc);
      }
    } else {
      const half* vp = reinterpret_cast<const half*>(v_cache) + base;
      #pragma unroll
      for (int it = 0; it < 4; ++it) {
        int i = tid + it * 128;
        int t = i >> 4;
        int c = (i & 15) << 2;
        *reinterpret_cast<uint2*>(&sh_kv[t][c]) = __ldg(reinterpret_cast<const uint2*>(vp + t * HD + c));
      }
    }
    __syncthreads();

    // 5) Rescale O and accumulate O[16][64] += P[16][32] @ V[32][64]
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      o0[nt] *= al_lo; o1[nt] *= al_lo;
      o2[nt] *= al_hi; o3[nt] *= al_hi;
      int col = nt * 8 + gid;
      #pragma unroll
      for (int kp = 0; kp < 2; ++kp) {
        int k = kp * 16;
        uint32_t b0 = (uint32_t)__half_as_ushort(sh_kv[k + gth * 2][col])
                    | ((uint32_t)__half_as_ushort(sh_kv[k + gth * 2 + 1][col]) << 16);
        uint32_t b1 = (uint32_t)__half_as_ushort(sh_kv[k + 8 + gth * 2][col])
                    | ((uint32_t)__half_as_ushort(sh_kv[k + 8 + gth * 2 + 1][col]) << 16);
        mma_m16n8k16_f32_f16(o0[nt], o1[nt], o2[nt], o3[nt], pa0[kp], pa1[kp], pa2[kp], pa3[kp], b0, b1);
      }
    }
    __syncthreads();
  }

  // Final normalize & write FP16 [M, 32, 64]
  const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
  if (r_lo < M) {
    half* dst = out_f16 + ((size_t)r_lo * NQ + qh) * HD;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      int c = nt * 8 + gth * 2;
      dst[c]     = __float2half(o0[nt] * inv_lo);
      dst[c + 1] = __float2half(o1[nt] * inv_lo);
    }
  }
  if (r_hi < M) {
    half* dst = out_f16 + ((size_t)r_hi * NQ + qh) * HD;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      int c = nt * 8 + gth * 2;
      dst[c]     = __float2half(o2[nt] * inv_hi);
      dst[c + 1] = __float2half(o3[nt] * inv_hi);
    }
  }
}

extern "C" __global__ __launch_bounds__(128, 3)
void lfm25_attn_prefill_q8(
    const half*    __restrict__ q_in,
    const int8_t*  __restrict__ k_cache_q,
    const half*    __restrict__ k_cache_s,
    const int8_t*  __restrict__ v_cache_q,
    const half*    __restrict__ v_cache_s,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_pos,
    half*          __restrict__ out_f16,
    int M)
{
  prefill_hd64_body<true>(q_in, k_cache_q, k_cache_s, v_cache_q, v_cache_s, page_table, d_pos, out_f16, M);
}

extern "C" __global__ __launch_bounds__(128, 3)
void lfm25_attn_prefill_fp16(
    const half*    __restrict__ q_in,
    const half*    __restrict__ k_cache_f16,
    const half*    __restrict__ v_cache_f16,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_pos,
    half*          __restrict__ out_f16,
    int M)
{
  prefill_hd64_body<false>(q_in, k_cache_f16, nullptr, v_cache_f16, nullptr, page_table, d_pos, out_f16, M);
}
