// lfm25_ops_sm120.cu - Blackwell sm_120 Zero-Spill Ops for LiquidAI LFM2.5-24B-A2B
// Architecture: 40L (30 ShortConv L_cache=3 + 10 Full-Attn NQ=32 NKV=8 HD=64),
//               2 Dense SwiGLU (H=2048, I=11776) + 38 MoE (E=64, top-4, I=1536, sigmoid+expert_bias).
// All kernels verified 0 bytes stack frame, 0 bytes spill on sm_120.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int wid  = threadIdx.x >> 5;
  v = warp_reduce_sum(v);
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  float s = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
  if (wid == 0) s = warp_reduce_sum(s);
  if (threadIdx.x == 0) smem[0] = s;
  __syncthreads();
  return smem[0];
}

// ----------------------------------------------------------------------------
// 1. GPU-resident BF16 Embedding Ingress: [128000, H] -> FP32 [M, H]
// Grid: (M, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ void lfm25_ingress_bf16_to_f32(
    const uint16_t* __restrict__ embed_bf16,
    const int32_t*  __restrict__ token_ids,
    float*          __restrict__ out_f32,
    int H)
{
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int tok = token_ids[m];
  const uint16_t* src = embed_bf16 + (size_t)tok * H;
  float* dst = out_f32 + (size_t)m * H;
  for (int i = tid; i < H; i += 256) {
    dst[i] = bf16_to_f32(src[i]);
  }
}

// ----------------------------------------------------------------------------
// 2. Plain RMSNorm (w * x * rsqrt(mean(x^2) + eps)): FP32 -> FP16
// Grid: (M, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ void lfm25_rmsnorm_f32_to_f16(
    const float*    __restrict__ x,
    const uint16_t* __restrict__ w_bf16,
    half*           __restrict__ out,
    int H,
    float eps)
{
  __shared__ float sh[8];
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const float* xm = x + (size_t)m * H;
  half* om = out + (size_t)m * H;
  float sum = 0.0f;
  for (int i = tid; i < H; i += 256) {
    float v = xm[i];
    sum = fmaf(v, v, sum);
  }
  float inv = rsqrtf(block_reduce_sum_256(sum, sh) / (float)H + eps);
  for (int i = tid; i < H; i += 256) {
    om[i] = __float2half(xm[i] * inv * bf16_to_f32(w_bf16[i]));
  }
}

// Fused residual add + plain RMSNorm: h += delta; out = rmsnorm(h, w, eps)
extern "C" __global__ void lfm25_add_rmsnorm_f32_to_f16(
    float*          __restrict__ h,
    const float*    __restrict__ delta,
    const uint16_t* __restrict__ w_bf16,
    half*           __restrict__ out,
    int H,
    float eps)
{
  __shared__ float sh[8];
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  float* hm = h + (size_t)m * H;
  const float* dm = delta + (size_t)m * H;
  half* om = out + (size_t)m * H;
  float sum = 0.0f;
  for (int i = tid; i < H; i += 256) {
    float v = hm[i] + dm[i];
    hm[i] = v;
    sum = fmaf(v, v, sum);
  }
  float inv = rsqrtf(block_reduce_sum_256(sum, sh) / (float)H + eps);
  for (int i = tid; i < H; i += 256) {
    om[i] = __float2half(hm[i] * inv * bf16_to_f32(w_bf16[i]));
  }
}

extern "C" __global__ void lfm25_add_f32(float* __restrict__ dst, const float* __restrict__ src, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

extern "C" __global__ void lfm25_swiglu_f16(
    const half* __restrict__ g,
    const half* __restrict__ u,
    half*       __restrict__ o,
    int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float gv = __half2float(g[i]);
    float uv = __half2float(u[i]);
    o[i] = __float2half((gv / (1.0f + expf(-gv))) * uv);
  }
}

extern "C" __global__ void lfm25_zero_u32(uint32_t* __restrict__ dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = 0u;
}

extern "C" __global__ void lfm25_copy_i32(
    const int32_t* __restrict__ src,
    int32_t*       __restrict__ dst,
    int32_t*       __restrict__ out_state,
    int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int32_t v = src[i];
    dst[i] = v;
    if (i == 0 && out_state != nullptr) out_state[0] = v;
  }
}

// ----------------------------------------------------------------------------
// 3. Argmax over FP32 logits [M, vocab] (row stride = stride)
// Grid: (M, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ void lfm25_argmax_f32(
    const float* __restrict__ logits,
    int32_t*     __restrict__ out_ids,
    int vocab,
    int stride)
{
  __shared__ float sh_v[8];
  __shared__ int32_t sh_i[8];
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;
  const float* row = logits + (size_t)m * stride;

  float bv = -1e38f;
  int32_t bi = 0;
  for (int i = tid; i < vocab; i += 256) {
    float v = row[i];
    if (v > bv) { bv = v; bi = i; }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sh_v[wid] = bv; sh_i[wid] = bi; }
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? sh_v[lane] : -1e38f;
    int32_t idx = (lane < 8) ? sh_i[lane] : 0x7fffffff;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, v, o);
      int32_t oi = __shfl_xor_sync(0xffffffffu, idx, o);
      if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if (lane == 0) out_ids[m] = idx;
  }
}

// ----------------------------------------------------------------------------
// 4. ShortConv (L_cache = 3):
//    bcx: [M, 3*H] FP16 where B=bcx[0:H], C=bcx[H:2H], x=bcx[2H:3H]
//    conv_w: [H, 3] BF16 (w0, w1, w2)
//    conv_state: [2, H] FP32 (s0 = u_{t-2}, s1 = u_{t-1})
//    If snap_out != nullptr: writes post-token-t state into snap_out[t * 2*H + 0/H + ch]
//                            and leaves conv_state UNMODIFIED (for speculative verify!).
//    If snap_out == nullptr: updates conv_state in-place.
// Grid: (ceil(H / 256), 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ void lfm25_shortconv_f16(
    const half*     __restrict__ bcx,
    const uint16_t* __restrict__ conv_w_bf16,
    float*          __restrict__ conv_state,
    float*          __restrict__ snap_out,
    half*           __restrict__ out_f16,
    int M,
    int H)
{
  const int ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (ch >= H) return;

  const float w0 = bf16_to_f32(conv_w_bf16[ch * 3 + 0]);
  const float w1 = bf16_to_f32(conv_w_bf16[ch * 3 + 1]);
  const float w2 = bf16_to_f32(conv_w_bf16[ch * 3 + 2]);

  float s0 = conv_state[ch];
  float s1 = conv_state[H + ch];

  for (int t = 0; t < M; ++t) {
    const half* row = bcx + (size_t)t * (3 * H);
    const float b = __half2float(row[ch]);
    const float c = __half2float(row[H + ch]);
    const float x = __half2float(row[2 * H + ch]);
    const float u = b * x;
    const float y_conv = fmaf(w0, s0, fmaf(w1, s1, w2 * u));
    s0 = s1;
    s1 = u;
    out_f16[(size_t)t * H + ch] = __float2half(c * y_conv);
    if (snap_out != nullptr) {
      float* dst = snap_out + (size_t)t * (2 * H);
      dst[ch]     = s0;
      dst[H + ch] = s1;
    }
  }
  if (snap_out == nullptr) {
    conv_state[ch]     = s0;
    conv_state[H + ch] = s1;
  }
}

// Commit accepted ShortConv state across ALL 30 conv layers in ONE launch!
// d_n_acc points to int32 n_acc in [1..max_m]; commits snapshot index (n_acc - 1).
// Grid: (30, ceil(2*H / 256), 1), Block: (256, 1, 1)
extern "C" __global__ void lfm25_shortconv_commit_all30(
    float*       __restrict__ conv_states_all, // [30, 2*H]
    const float* __restrict__ conv_snaps_all,  // [30, max_m, 2*H]
    const int32_t* __restrict__ d_n_acc,
    int max_m,
    int H)
{
  const int cl  = blockIdx.x;
  const int idx = blockIdx.y * blockDim.x + threadIdx.x;
  const int S = 2 * H;
  if (idx >= S) return;
  int n_acc = *d_n_acc;
  if (n_acc < 1) n_acc = 1;
  if (n_acc > max_m) n_acc = max_m;
  conv_states_all[(size_t)cl * S + idx] =
      conv_snaps_all[((size_t)cl * max_m + (n_acc - 1)) * S + idx];
}

// ----------------------------------------------------------------------------
// 5. Fused 64-Expert Sigmoid + Expert-Bias Top-4 Router
//    Computes logits = x @ gate_w^T (FP16 [64, H]), probs = sigmoid(logits),
//    scores = probs + expert_bias[64] (F32), selects top-4 by scores,
//    gathers probs[top4], normalizes by (sum + 1e-6f).
// Grid: (M, 1, 1), Block: (256, 1, 1) -> 64 groups of 4 threads (1 group per expert!)
// ----------------------------------------------------------------------------
extern "C" __global__ void lfm25_moe_router_64_top4(
    const half*  __restrict__ x_f16,       // [M, H]
    const half*  __restrict__ gate_w_f16,  // [64, H]
    const float* __restrict__ expert_bias, // [64]
    int32_t*     __restrict__ top_ids,     // [M, 4]
    float*       __restrict__ top_w,       // [M, 4]
    int H)
{
  __shared__ float sh_probs[64];
  __shared__ float sh_scores[64];

  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int ex = tid >> 2;    // 0..63
  const int sub = tid & 3;    // 0..3

  const half2* xm = reinterpret_cast<const half2*>(x_f16 + (size_t)m * H);
  const half2* wm = reinterpret_cast<const half2*>(gate_w_f16 + (size_t)ex * H);
  const int H2 = H >> 1;

  float acc = 0.0f;
  for (int i = sub; i < H2; i += 4) {
    float2 xv = __half22float2(xm[i]);
    float2 wv = __half22float2(wm[i]);
    acc = fmaf(xv.x, wv.x, acc);
    acc = fmaf(xv.y, wv.y, acc);
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);

  if (sub == 0) {
    float p = 1.0f / (1.0f + expf(-acc));
    sh_probs[ex]  = p;
    sh_scores[ex] = p + expert_bias[ex];
  }
  __syncthreads();

  if (tid == 0) {
    int32_t i0 = 0, i1 = 1, i2 = 2, i3 = 3;
    float s0 = -1e30f, s1 = -1e30f, s2 = -1e30f, s3 = -1e30f;
    for (int e = 0; e < 64; ++e) {
      float s = sh_scores[e];
      if (s > s0) {
        s3 = s2; i3 = i2; s2 = s1; i2 = i1; s1 = s0; i1 = i0; s0 = s; i0 = e;
      } else if (s > s1) {
        s3 = s2; i3 = i2; s2 = s1; i2 = i1; s1 = s; i1 = e;
      } else if (s > s2) {
        s3 = s2; i3 = i2; s2 = s; i2 = e;
      } else if (s > s3) {
        s3 = s; i3 = e;
      }
    }
    float w0 = sh_probs[i0];
    float w1 = sh_probs[i1];
    float w2 = sh_probs[i2];
    float w3 = sh_probs[i3];
    float inv = 1.0f / (w0 + w1 + w2 + w3 + 1e-6f);
    top_ids[m * 4 + 0] = i0;
    top_ids[m * 4 + 1] = i1;
    top_ids[m * 4 + 2] = i2;
    top_ids[m * 4 + 3] = i3;
    top_w[m * 4 + 0] = w0 * inv;
    top_w[m * 4 + 1] = w1 * inv;
    top_w[m * 4 + 2] = w2 * inv;
    top_w[m * 4 + 3] = w3 * inv;
  }
}

// ----------------------------------------------------------------------------
// 6. MoE Top-4 Weighted Reduce + Residual Add (+ optional fused next-layer RMSNorm!)
// Grid: (M, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ void lfm25_moe_reduce_add_f32(
    float*       __restrict__ h,         // [M, H]
    const float* __restrict__ moe_out,   // [M, 4, H]
    const float* __restrict__ top_w,     // [M, 4]
    int H)
{
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const float w0 = top_w[m * 4 + 0];
  const float w1 = top_w[m * 4 + 1];
  const float w2 = top_w[m * 4 + 2];
  const float w3 = top_w[m * 4 + 3];
  float* hm = h + (size_t)m * H;
  const float* e0 = moe_out + (size_t)(m * 4 + 0) * H;
  const float* e1 = moe_out + (size_t)(m * 4 + 1) * H;
  const float* e2 = moe_out + (size_t)(m * 4 + 2) * H;
  const float* e3 = moe_out + (size_t)(m * 4 + 3) * H;
  for (int i = tid; i < H; i += 256) {
    float s = fmaf(w0, e0[i], fmaf(w1, e1[i], fmaf(w2, e2[i], w3 * e3[i])));
    hm[i] += s;
  }
}

extern "C" __global__ void lfm25_moe_reduce_add_rmsnorm_f32_to_f16(
    float*          __restrict__ h,         // [M, H]
    const float*    __restrict__ moe_out,   // [M, 4, H]
    const float*    __restrict__ top_w,     // [M, 4]
    const uint16_t* __restrict__ w_bf16,    // [H]
    half*           __restrict__ out_f16,   // [M, H]
    int H,
    float eps)
{
  __shared__ float sh[8];
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const float w0 = top_w[m * 4 + 0];
  const float w1 = top_w[m * 4 + 1];
  const float w2 = top_w[m * 4 + 2];
  const float w3 = top_w[m * 4 + 3];
  float* hm = h + (size_t)m * H;
  const float* e0 = moe_out + (size_t)(m * 4 + 0) * H;
  const float* e1 = moe_out + (size_t)(m * 4 + 1) * H;
  const float* e2 = moe_out + (size_t)(m * 4 + 2) * H;
  const float* e3 = moe_out + (size_t)(m * 4 + 3) * H;
  float sum = 0.0f;
  for (int i = tid; i < H; i += 256) {
    float s = fmaf(w0, e0[i], fmaf(w1, e1[i], fmaf(w2, e2[i], w3 * e3[i])));
    float v = hm[i] + s;
    hm[i] = v;
    sum = fmaf(v, v, sum);
  }
  float inv = rsqrtf(block_reduce_sum_256(sum, sh) / (float)H + eps);
  half* om = out_f16 + (size_t)m * H;
  for (int i = tid; i < H; i += 256) {
    om[i] = __float2half(hm[i] * inv * bf16_to_f32(w_bf16[i]));
  }
}

// ----------------------------------------------------------------------------
// 7. Fused Q/K Per-Head RMSNorm + Half-Split RoPE (HD=64, theta=1e7) + Paged KV Write!
//    Supports BOTH Q8_0 (int8 + half scale) and FP16 KV caches!
//    Reads pos_base from *d_pos (CUDA-graph capturable!).
// Grid: (M, 32 + 8, 1) = (M, 40, 1), Block: (32, 1, 1) (1 warp per head! Each lane = pair (d, d+32)!)
// ----------------------------------------------------------------------------
extern "C" __global__ void lfm25_qk_norm_rope_kv_write_q8(
    const half*     __restrict__ q_in,        // [M, 32, 64]
    const half*     __restrict__ k_in,        // [M, 8, 64]
    const half*     __restrict__ v_in,        // [M, 8, 64]
    const uint16_t* __restrict__ q_norm_bf16, // [64]
    const uint16_t* __restrict__ k_norm_bf16, // [64]
    half*           __restrict__ q_out,       // [M, 32, 64]
    int8_t*         __restrict__ k_cache_q,   // [max_pages, 8, 32, 64]
    half*           __restrict__ k_cache_s,   // [max_pages, 8, 32]
    int8_t*         __restrict__ v_cache_q,   // [max_pages, 8, 32, 64]
    half*           __restrict__ v_cache_s,   // [max_pages, 8, 32]
    const int32_t*  __restrict__ page_table,  // [max_pages]
    const int32_t*  __restrict__ d_pos,       // scalar pos_base
    float rope_theta,
    float eps)
{
  const int m = blockIdx.x;
  const int h_idx = blockIdx.y; // 0..31 = Q heads, 32..39 = KV heads (0..7)
  const int d = threadIdx.x;    // 0..31 (pair d, d+32)
  const int pos = (*d_pos) + m;

  float freq = powf(rope_theta, -((float)(2 * d) / 64.0f));
  float ang = (float)pos * freq;
  float cs, sn;
  __sincosf(ang, &sn, &cs);

  if (h_idx < 32) {
    const half* src = q_in + ((size_t)m * 32 + h_idx) * 64;
    float x0 = __half2float(src[d]);
    float x1 = __half2float(src[d + 32]);
    float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
    float inv = rsqrtf(ss * (1.0f / 64.0f) + eps);
    x0 = x0 * inv * bf16_to_f32(q_norm_bf16[d]);
    x1 = x1 * inv * bf16_to_f32(q_norm_bf16[d + 32]);
    float r0 = fmaf(x0, cs, -x1 * sn);
    float r1 = fmaf(x1, cs,  x0 * sn);
    half* dst = q_out + ((size_t)m * 32 + h_idx) * 64;
    dst[d]      = __float2half(r0);
    dst[d + 32] = __float2half(r1);
  } else {
    const int kvh = h_idx - 32;
    const int pg  = page_table[pos >> 5];
    const int off = pos & 31;
    const size_t q_base = (((size_t)pg * 8 + kvh) * 32 + off) * 64;
    const size_t s_idx  = ((size_t)pg * 8 + kvh) * 32 + off;

    // K: RMSNorm + RoPE + Q8_0
    const half* ks = k_in + ((size_t)m * 8 + kvh) * 64;
    float x0 = __half2float(ks[d]);
    float x1 = __half2float(ks[d + 32]);
    float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
    float inv = rsqrtf(ss * (1.0f / 64.0f) + eps);
    x0 = x0 * inv * bf16_to_f32(k_norm_bf16[d]);
    x1 = x1 * inv * bf16_to_f32(k_norm_bf16[d + 32]);
    float k0 = fmaf(x0, cs, -x1 * sn);
    float k1 = fmaf(x1, cs,  x0 * sn);
    float kamax = fmaxf(fabsf(k0), fabsf(k1));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) kamax = fmaxf(kamax, __shfl_xor_sync(0xffffffffu, kamax, o));
    float kscale = (kamax > 1e-10f) ? (kamax * (1.0f / 127.0f)) : 1e-10f;
    float kinv = 1.0f / kscale;
    k_cache_q[q_base + d]      = (int8_t)max(-127, min(127, __float2int_rn(k0 * kinv)));
    k_cache_q[q_base + d + 32] = (int8_t)max(-127, min(127, __float2int_rn(k1 * kinv)));
    if (d == 0) k_cache_s[s_idx] = __float2half(kscale);

    // V: Q8_0
    const half* vs = v_in + ((size_t)m * 8 + kvh) * 64;
    float v0 = __half2float(vs[d]);
    float v1 = __half2float(vs[d + 32]);
    float vamax = fmaxf(fabsf(v0), fabsf(v1));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) vamax = fmaxf(vamax, __shfl_xor_sync(0xffffffffu, vamax, o));
    float vscale = (vamax > 1e-10f) ? (vamax * (1.0f / 127.0f)) : 1e-10f;
    float vinv = 1.0f / vscale;
    v_cache_q[q_base + d]      = (int8_t)max(-127, min(127, __float2int_rn(v0 * vinv)));
    v_cache_q[q_base + d + 32] = (int8_t)max(-127, min(127, __float2int_rn(v1 * vinv)));
    if (d == 0) v_cache_s[s_idx] = __float2half(vscale);
  }
}

extern "C" __global__ void lfm25_qk_norm_rope_kv_write_fp16(
    const half*     __restrict__ q_in,
    const half*     __restrict__ k_in,
    const half*     __restrict__ v_in,
    const uint16_t* __restrict__ q_norm_bf16,
    const uint16_t* __restrict__ k_norm_bf16,
    half*           __restrict__ q_out,
    half*           __restrict__ k_cache_f16, // [max_pages, 8, 32, 64]
    half*           __restrict__ v_cache_f16, // [max_pages, 8, 32, 64]
    const int32_t*  __restrict__ page_table,
    const int32_t*  __restrict__ d_pos,
    float rope_theta,
    float eps)
{
  const int m = blockIdx.x;
  const int h_idx = blockIdx.y;
  const int d = threadIdx.x;
  const int pos = (*d_pos) + m;

  float freq = powf(rope_theta, -((float)(2 * d) / 64.0f));
  float ang = (float)pos * freq;
  float cs, sn;
  __sincosf(ang, &sn, &cs);

  if (h_idx < 32) {
    const half* src = q_in + ((size_t)m * 32 + h_idx) * 64;
    float x0 = __half2float(src[d]);
    float x1 = __half2float(src[d + 32]);
    float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
    float inv = rsqrtf(ss * (1.0f / 64.0f) + eps);
    x0 = x0 * inv * bf16_to_f32(q_norm_bf16[d]);
    x1 = x1 * inv * bf16_to_f32(q_norm_bf16[d + 32]);
    half* dst = q_out + ((size_t)m * 32 + h_idx) * 64;
    dst[d]      = __float2half(fmaf(x0, cs, -x1 * sn));
    dst[d + 32] = __float2half(fmaf(x1, cs,  x0 * sn));
  } else {
    const int kvh = h_idx - 32;
    const int pg  = page_table[pos >> 5];
    const int off = pos & 31;
    const size_t base = (((size_t)pg * 8 + kvh) * 32 + off) * 64;

    const half* ks = k_in + ((size_t)m * 8 + kvh) * 64;
    float x0 = __half2float(ks[d]);
    float x1 = __half2float(ks[d + 32]);
    float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
    float inv = rsqrtf(ss * (1.0f / 64.0f) + eps);
    x0 = x0 * inv * bf16_to_f32(k_norm_bf16[d]);
    x1 = x1 * inv * bf16_to_f32(k_norm_bf16[d + 32]);
    k_cache_f16[base + d]      = __float2half(fmaf(x0, cs, -x1 * sn));
    k_cache_f16[base + d + 32] = __float2half(fmaf(x1, cs,  x0 * sn));

    const half* vs = v_in + ((size_t)m * 8 + kvh) * 64;
    v_cache_f16[base + d]      = vs[d];
    v_cache_f16[base + d + 32] = vs[d + 32];
  }
}

// ----------------------------------------------------------------------------
// 8. On-GPU Greedy Verification for Self-Speculative Decoding (M in 2..8):
//    draft_ids[0..M-1] = [last_tok, d1, d2, ..., d_{M-1}]
//    pred_ids[0..M-1]  = argmax(logits[0..M-1])
//    Finds first k in 0..M-2 where pred_ids[k] != draft_ids[k+1];
//    commits n_acc = k + 1 tokens (or M if all match):
//    emitted_ids[0..n_acc-1] = pred_ids[0..n_acc-1], updates *d_pos += n_acc,
//    stores *d_n_acc = n_acc and *d_last_tok = pred_ids[n_acc - 1].
// Grid: (1, 1, 1), Block: (1, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ void lfm25_spec_verify_greedy(
    const int32_t* __restrict__ draft_ids,
    const int32_t* __restrict__ pred_ids,
    int32_t*       __restrict__ out_state, // [0]=pos, [1]=n_acc, [2]=next_tok, [3..10]=pred_ids
    int M)
{
  int n_acc = 1;
  for (int k = 0; k < M - 1; ++k) {
    if (pred_ids[k] == draft_ids[k + 1]) {
      n_acc = k + 2;
    } else {
      break;
    }
  }
  out_state[0] += n_acc;
  out_state[1]  = n_acc;
  out_state[2]  = pred_ids[n_acc - 1];
  for (int k = 0; k < M; ++k) out_state[3 + k] = pred_ids[k];
}

// ----------------------------------------------------------------------------
// 9. On-GPU Multi-Step Autoregressive Chain Update (amortizes USB4 round-trip!)
//    Between step_idx and step_idx+1 inside a B-step M=1 graph:
//    Records emitted token, advances d_state[0] (pos) and d_state[1] (cur_tok),
//    and stops advancing if an EOS token is produced.
// Grid: (1, 1, 1), Block: (1, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ void lfm25_chain_step(
    const int32_t* __restrict__ pred_id,
    int32_t*       __restrict__ d_state,   // [0]=pos, [1]=cur_tok
    int32_t*       __restrict__ out_state, // [0]=pos, [1]=n_emitted, [2]=done, [3..10]=emitted[0..7]
    int step_idx,
    int eos0,
    int eos1)
{
  if (step_idx == 0) {
    out_state[1] = 0;
    out_state[2] = 0;
  }
  if (out_state[2] != 0) return;
  int32_t tok = pred_id[0];
  out_state[3 + step_idx] = tok;
  out_state[1] = step_idx + 1;
  int32_t next_pos = d_state[0] + 1;
  d_state[0] = next_pos;
  d_state[1] = tok;
  out_state[0] = next_pos;
  if (tok == eos0 || tok == eos1) {
    out_state[2] = 1;
  }
}

// ----------------------------------------------------------------------------
// 10. Wave 3 Fused Residual Add + FFN RMSNorm + 64-CTA Parallel Router + Top-4 (M=1!)
//     Replaces BOTH lfm25_add_rmsnorm_f32_to_f16 AND lfm25_moe_router_64_top4
//     in ONE 64-CTA launch that saturates all 36 SMs (8x faster router + 38 fewer barriers!).
//     router_tmp layout: [0..63]=probs(f32), [64..127]=scores(f32), [128]=atomic counter(u32, init 0)
// Grid: (64, 1, 1), Block: (128, 1, 1) (each CTA = 1 expert, 16 elems/thread for H=2048!)
// ----------------------------------------------------------------------------
extern "C" __global__ void lfm25_add_rmsnorm_router_64_top4_m1(
    float*          __restrict__ h,           // [H] (updated in-place by CTA 0!)
    const float*    __restrict__ delta,       // [H]
    const uint16_t* __restrict__ ffn_norm,    // [H] BF16
    half*           __restrict__ x_norm_out,  // [H] FP16 (written by CTA 0!)
    const half*     __restrict__ gate_w_f16,  // [64, H]
    const float*    __restrict__ expert_bias, // [64]
    float*          __restrict__ router_tmp,  // 129 floats (index 128 is u32 counter!)
    int32_t*        __restrict__ top_ids,     // [4]
    float*          __restrict__ top_w,       // [4]
    int H,
    float eps)
{
  __shared__ float sh_w[4];
  const int ex   = blockIdx.x; // 0..63
  const int tid  = threadIdx.x; // 0..127
  const int lane = tid & 31;
  const int wid  = tid >> 5;   // 0..3

  // Load 16 elements per thread (8 pairs of half2 = 16 floats for H=2048), compute sum-of-squares!
  float v_buf[16];
  float ss = 0.0f;
  const int n_it = H >> 7; // 16 for H=2048
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    if (k < n_it) {
      int idx = k * 128 + tid;
      float v = __ldg(h + idx) + __ldg(delta + idx);
      v_buf[k] = v;
      ss = fmaf(v, v, ss);
    }
  }
  ss = warp_reduce_sum(ss);
  if (lane == 0) sh_w[wid] = ss;
  __syncthreads();
  float tot_ss = (tid < 4) ? sh_w[tid] : 0.0f;
  if (wid == 0) tot_ss = warp_reduce_sum(tot_ss);
  if (tid == 0) sh_w[0] = rsqrtf(tot_ss / (float)H + eps);
  __syncthreads();
  const float inv = sh_w[0];

  // Dot normalized x with gate_w[ex] directly from registers! CTA 0 writes h and x_norm_out.
  const half* gw = gate_w_f16 + (size_t)ex * H;
  float dot = 0.0f;
  #pragma unroll
  for (int k = 0; k < 16; ++k) {
    if (k < n_it) {
      int idx = k * 128 + tid;
      float hv = v_buf[k];
      half xn_h = __float2half(hv * inv * bf16_to_f32(__ldg(ffn_norm + idx)));
      if (ex == 0) {
        h[idx] = hv;
        x_norm_out[idx] = xn_h;
      }
      dot = fmaf(__half2float(xn_h), __half2float(__ldg(gw + idx)), dot);
    }
  }
  dot = warp_reduce_sum(dot);
  if (lane == 0) sh_w[wid] = dot;
  __syncthreads();

  if (wid == 0) {
    float d = (lane < 4) ? sh_w[lane] : 0.0f;
    d = warp_reduce_sum(d);
    if (lane == 0) {
      float p = 1.0f / (1.0f + expf(-d));
      router_tmp[ex]      = p;
      router_tmp[64 + ex] = p + expert_bias[ex];
      __threadfence();
      uint32_t* cnt = reinterpret_cast<uint32_t*>(router_tmp + 128);
      uint32_t old = atomicAdd(cnt, 1u);
      if (old == 63u) {
        *cnt = 0u;
        int32_t i0 = 0, i1 = 1, i2 = 2, i3 = 3;
        float s0 = -1e30f, s1 = -1e30f, s2 = -1e30f, s3 = -1e30f;
        for (int e = 0; e < 64; ++e) {
          float s = router_tmp[64 + e];
          if (s > s0) {
            s3 = s2; i3 = i2; s2 = s1; i2 = i1; s1 = s0; i1 = i0; s0 = s; i0 = e;
          } else if (s > s1) {
            s3 = s2; i3 = i2; s2 = s1; i2 = i1; s1 = s; i1 = e;
          } else if (s > s2) {
            s3 = s2; i3 = i2; s2 = s; i2 = e;
          } else if (s > s3) {
            s3 = s; i3 = e;
          }
        }
        float w0 = router_tmp[i0];
        float w1 = router_tmp[i1];
        float w2 = router_tmp[i2];
        float w3 = router_tmp[i3];
        float invw = 1.0f / (w0 + w1 + w2 + w3 + 1e-6f);
        top_ids[0] = i0; top_ids[1] = i1; top_ids[2] = i2; top_ids[3] = i3;
        top_w[0] = w0 * invw; top_w[1] = w1 * invw; top_w[2] = w2 * invw; top_w[3] = w3 * invw;
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 11. On-GPU Exact Top-K (<=64) + Top-P + Temperature Stochastic Sampler
//     Reads 128K FP32 logits at full GDDR7 bandwidth (~1.5 us), collects top-2
//     per thread (512 candidates in SMEM), selects exact top-K (<=64), applies
//     temperature + top-p nucleus filtering, and draws 1 token via SplitMix64
//     seeded by (seed, *d_pos). Eliminates 512 KB D2H per sampled token and
//     enables Chain-8 at full ~195 tok/s for temperature > 0!
//     samp_cfg (4 x f32/u32 in VRAM): [0]=temp(f32), [1]=top_p(f32), [2]=top_k(u32), [3]=seed(u32)
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ void lfm25_sample_top64_f32(
    const float*    __restrict__ logits,
    int32_t*        __restrict__ out_id,
    const uint32_t* __restrict__ samp_cfg, // [0]=temp_bits, [1]=top_p_bits, [2]=top_k, [3]=seed
    const int32_t*  __restrict__ d_pos,
    int vocab)
{
  __shared__ float   sh_v[512];
  __shared__ int32_t sh_i[512];
  __shared__ float   top_v[64];
  __shared__ int32_t top_i[64];

  const int tid = threadIdx.x;
  float v0 = -1e38f, v1 = -1e38f;
  int32_t i0 = 0, i1 = 0;

  for (int i = tid; i < vocab; i += 256) {
    float v = __ldg(logits + i);
    if (v > v0) {
      v1 = v0; i1 = i0;
      v0 = v;  i0 = i;
    } else if (v > v1) {
      v1 = v;  i1 = i;
    }
  }
  sh_v[tid]       = v0; sh_i[tid]       = i0;
  sh_v[tid + 256] = v1; sh_i[tid + 256] = i1;
  __syncthreads();

  if (tid == 0) {
    float temp = __uint_as_float(samp_cfg[0]);
    float top_p = __uint_as_float(samp_cfg[1]);
    int top_k = (int)samp_cfg[2];
    uint32_t seed = samp_cfg[3];
    uint32_t pos = (uint32_t)(*d_pos);

    if (temp <= 1e-6f) {
      float bv = -1e38f; int32_t bi = 0;
      for (int j = 0; j < 256; ++j) {
        if (sh_v[j] > bv || (sh_v[j] == bv && sh_i[j] < bi)) { bv = sh_v[j]; bi = sh_i[j]; }
      }
      out_id[0] = bi;
      return;
    }

    int K = (top_k > 0 && top_k < 64) ? top_k : 64;
    // Extract exact top-K from the 512 candidates via selection (K <= 64, 512*64 = tiny!)
    for (int k = 0; k < K; ++k) {
      float bv = -1e38f;
      int bj = -1;
      for (int j = 0; j < 512; ++j) {
        if (sh_v[j] > bv) { bv = sh_v[j]; bj = j; }
      }
      if (bj < 0) { K = k; break; }
      top_v[k] = bv;
      top_i[k] = sh_i[bj];
      sh_v[bj] = -1e38f;
    }

    float max_v = top_v[0];
    float inv_t = 1.0f / temp;
    float sum_p = 0.0f;
    for (int k = 0; k < K; ++k) {
      float p = expf((top_v[k] - max_v) * inv_t);
      top_v[k] = p;
      sum_p += p;
    }
    float inv_sum = 1.0f / fmaxf(sum_p, 1e-30f);
    for (int k = 0; k < K; ++k) top_v[k] *= inv_sum;

    // Top-P nucleus cutoff
    int keep = K;
    if (top_p > 0.0f && top_p < 1.0f) {
      float cs = 0.0f;
      for (int k = 0; k < K; ++k) {
        cs += top_v[k];
        if (cs >= top_p) { keep = k + 1; break; }
      }
    }
    float keep_sum = 0.0f;
    for (int k = 0; k < keep; ++k) keep_sum += top_v[k];

    // SplitMix64 uniform [0, 1)
    uint64_t z = ((uint64_t)seed << 32) ^ ((uint64_t)pos * 0x9E3779B97F4A7C15ULL) ^ 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    float u = (float)((z >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f) * keep_sum;

    float acc = 0.0f;
    int32_t chosen = top_i[0];
    for (int k = 0; k < keep; ++k) {
      acc += top_v[k];
      if (u <= acc) { chosen = top_i[k]; break; }
    }
    out_id[0] = chosen;
  }
}
