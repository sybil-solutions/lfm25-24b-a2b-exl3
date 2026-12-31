#!/usr/bin/env python3
"""
run_lfm25.py - Standalone High-Speed Dual-Backend Engine for LiquidAI/LFM2.5-24B-A2B
(0xBakeer/TandemLLM-LFM2.5-24B-A2B-EXL3-4.0, 40L Hybrid: 30 ShortConv + 10 HD=64 GQA-4 Attn,
2 Dense SwiGLU + 38 Sparse 64-Expert Top-4 MoE, 100% GPU-Resident Weights + BF16 Embeddings)
+ Zero-Cost Suffix/N-Gram Self-Speculative Decoding (100% Bit-Exact Greedy Parity, 0 MiB VRAM!)
+ Full 131,072-token (128K) Paged KV Cache (Q8_0 1.29 GiB default or Lossless FP16 2.50 GiB)
+ Multi-Slot GPU Prefix Cache (zero-copy D2D VRAM snapshots).

Works out of the box on BOTH:
  - Native Linux / Windows-WSL2 PCIe NVIDIA GPUs via libcuda.so.1 (zero PyTorch / zero tinygrad!)
  - Apple Silicon macOS + RTX 5060 Ti 16GB over Chestnut ASM2464 USB4 (zero NVIDIA macOS drivers!)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import gpu_backend


def align256(n: int) -> int:
  return (int(n) + 255) & ~255


def exl3_smem_bytes(tn: int, bits: int, half_k: bool = False, kstep: int = 4, sh_stages: int = 3) -> int:
  tile_u16 = 16 * bits + (8 if half_k else 0)
  return max(2 * 16 * 128 * 2 + sh_stages * kstep * (tn // 16) * tile_u16 * 2, 16 * tn * 4)


def exl3_prehad_m16_smem_bytes(tn: int, bits: int, half_k: bool = False) -> int:
  tile_u16 = 16 * bits + (8 if half_k else 0)
  return max(3 * 16 * 64 * 2 + 3 * 4 * (tn // 16) * tile_u16 * 2, 16 * tn * 4)


def exl3_prehad_m64_smem_bytes(bits: int, half_k: bool = False) -> int:
  tile_u16 = 16 * bits + (8 if half_k else 0)
  return 3 * 64 * 64 * 2 + 3 * 4 * 8 * tile_u16 * 2


def exl3_prehad_m128_smem_bytes(bits: int, half_k: bool = False) -> int:
  tile_u16 = 16 * bits + (8 if half_k else 0)
  return 3 * 128 * 64 * 2 + 3 * 4 * 8 * tile_u16 * 2


def default_model_dir() -> Path:
  env = os.environ.get("LFM25_MODEL_DIR")
  if env:
    return Path(env).expanduser()
  for p in (
    Path.home() / "models/lfm25-24b-a2b-exl3-4.0bpw",
    Path("/mnt/llm_models/lfm25-24b-a2b-exl3-4.0bpw"),
    ROOT / "models/lfm25-24b-a2b-exl3-4.0bpw",
  ):
    if p.exists():
      return p
  return Path.home() / "models/lfm25-24b-a2b-exl3-4.0bpw"


# ---------------------------------------------------------------------------
# Safetensors Reader (multi-shard or single-file, zero-copy pread)
# ---------------------------------------------------------------------------
class SafetensorsDir:
  def __init__(self, path: Path):
    self.root = Path(path)
    self.fds: dict[str, int] = {}
    self.bases: dict[str, int] = {}
    self.meta: dict[str, tuple[str, str, list[int], int, int]] = {}

    idx_p = self.root / "model.safetensors.index.json"
    if idx_p.exists():
      wmap = json.loads(idx_p.read_text())["weight_map"]
      shards = sorted(set(wmap.values()))
    else:
      shards = sorted(p.name for p in self.root.glob("*.safetensors"))

    for sf in shards:
      fp = self.root / sf
      fd = os.open(str(fp), os.O_RDONLY)
      if sys.platform == "darwin":
        try:
          import fcntl
          fcntl.fcntl(fd, 48, 1)  # F_NOCACHE -> keep macOS 16GB RAM clean
        except Exception:
          pass
      self.fds[sf] = fd
      hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
      hdr = json.loads(os.pread(fd, hlen, 8))
      base = 8 + hlen
      self.bases[sf] = base
      for k, info in hdr.items():
        if k == "__metadata__":
          continue
        off0, off1 = info["data_offsets"]
        self.meta[k] = (sf, info["dtype"], info["shape"], base + off0, off1 - off0)

  def read_raw(self, name: str) -> bytes:
    sf, _dt, _sh, off, nb = self.meta[name]
    return os.pread(self.fds[sf], nb, off)

  def read_into(self, name: str, dst: memoryview, dst_off: int) -> int:
    sf, _dt, _sh, off, nb = self.meta[name]
    raw = os.pread(self.fds[sf], nb, off)
    dst[dst_off : dst_off + nb] = raw
    return nb

  def info(self, name: str):
    return self.meta[name]

  def close(self):
    for fd in self.fds.values():
      try:
        os.close(fd)
      except Exception:
        pass
    self.fds.clear()


# ---------------------------------------------------------------------------
# Zero-Cost Prompt + Generation N-Gram / Suffix Drafter (0 MiB VRAM!)
# ---------------------------------------------------------------------------
class NgramDrafter:
  """
  O(1) incremental multi-order n-gram suffix matcher over prompt + generated tokens.
  Matches longest suffix n in (5, 4, 3, 2):
    - n >= 3 match -> drafts up to `max_draft` tokens (default 7 -> M=8 verify)
    - n == 2 match -> drafts up to `min(max_draft, k2)` tokens (default 3 -> M=4 verify)
    - no match     -> returns [] -> engine runs base M=1 with ZERO wasted compute!
  """
  def __init__(self, max_draft: int = 7, k2_draft: int = 3, min_n: int = 2, max_n: int = 5):
    self.max_draft = max(0, min(7, int(max_draft)))
    self.k2_draft = max(0, min(self.max_draft, int(k2_draft)))
    self.min_n = int(min_n)
    self.max_n = int(max_n)
    self.seq: list[int] = []
    self.tables: dict[int, dict[tuple[int, ...], int]] = {
      n: {} for n in range(self.min_n, self.max_n + 1)
    }

  def reset(self, prompt_ids: list[int]):
    self.seq = list(prompt_ids)
    for t in self.tables.values():
      t.clear()
    L = len(self.seq)
    seq = self.seq
    for n, tbl in self.tables.items():
      if L > n:
        # Index positions i where seq[i-n : i] predicts seq[i : ...]
        for i in range(n, L):
          tbl[tuple(seq[i - n : i])] = i

  def append(self, new_tokens: list[int]):
    seq = self.seq
    start = len(seq)
    seq.extend(new_tokens)
    end = len(seq)
    for n, tbl in self.tables.items():
      i0 = max(n, start)
      for i in range(i0, end):
        tbl[tuple(seq[i - n : i])] = i

  def propose(self, eos_ids: set[int]) -> list[int]:
    if self.max_draft <= 0:
      return []
    seq = self.seq
    L = len(seq)
    for n in range(self.max_n, self.min_n - 1, -1):
      if L < n:
        continue
      key = tuple(seq[L - n : L])
      pos = self.tables[n].get(key)
      if pos is None or pos >= L:
        continue
      # Avoid self-match at the very end if seq wasn't updated yet
      limit = self.max_draft if n >= 3 else self.k2_draft
      if limit <= 0:
        continue
      out = []
      p = pos
      while len(out) < limit and p < L:
        tok = seq[p]
        if tok in eos_ids:
          break
        out.append(tok)
        p += 1
      if out:
        return out
    return []


# ---------------------------------------------------------------------------
# LFM2.5-24B-A2B Standalone Dual-Backend Engine
# ---------------------------------------------------------------------------
class Lfm25Engine:
  def __init__(
    self,
    model_dir: Path | str | None = None,
    max_ctx: int = 131072,
    kv_dtype: str = "q8",
    prefill_chunk: int = 256,
    prefix_slots: int = 2,
    prefix_max_toks: int = 16384,
    attn_splits: int = 16,
    spec_mode: str = "ngram",
    max_draft: int = 7,
    k2_draft: int = 3,
    min_ngram: int = 4,
    chain_steps: int = 8,
    backend: str = "auto",
    device_id: int = 0,
    verbose: bool = True,
  ):
    t0 = time.perf_counter()
    self.model_dir = Path(model_dir) if model_dir else default_model_dir()
    self.cfg = json.loads((self.model_dir / "config.json").read_text())

    self.L         = int(self.cfg["num_hidden_layers"])        # 40
    self.H         = int(self.cfg["hidden_size"])              # 2048
    self.V         = int(self.cfg["vocab_size"])               # 128000
    self.I_DENSE   = int(self.cfg["intermediate_size"])        # 11776
    self.I_MOE     = int(self.cfg["moe_intermediate_size"])    # 1536
    self.NUM_DENSE = int(self.cfg["num_dense_layers"])         # 2
    self.E         = int(self.cfg["num_experts"])              # 64
    self.TOP_K     = int(self.cfg["num_experts_per_tok"])      # 4
    self.NQ        = int(self.cfg["num_attention_heads"])      # 32
    self.NKV       = int(self.cfg["num_key_value_heads"])      # 8
    self.HD        = self.H // self.NQ                         # 64
    self.RMS_EPS   = float(self.cfg.get("norm_eps", 1e-5))
    self.ROPE_THETA = float(self.cfg.get("rope_parameters", {}).get("rope_theta", 10000000.0))
    self.layer_types = list(self.cfg["layer_types"])
    self.conv_layers = [i for i, t in enumerate(self.layer_types) if t == "conv"]
    self.attn_layers = [i for i, t in enumerate(self.layer_types) if t == "full_attention"]
    self.conv_idx    = {l: i for i, l in enumerate(self.conv_layers)}
    self.attn_idx    = {l: i for i, l in enumerate(self.attn_layers)}
    self.N_CONV      = len(self.conv_layers)                   # 30
    self.N_ATTN      = len(self.attn_layers)                   # 10

    self.max_ctx       = min(int(max_ctx), int(self.cfg.get("max_position_embeddings", 131072)))
    self.PAGE_SZ       = 32
    self.max_pages     = (self.max_ctx + self.PAGE_SZ - 1) // self.PAGE_SZ
    self.kv_dtype      = kv_dtype.lower()
    assert self.kv_dtype in ("q8", "fp16"), f"Unsupported kv_dtype={kv_dtype}"
    self.prefill_chunk = int(prefill_chunk)
    assert self.prefill_chunk in (64, 128, 256), "prefill_chunk must be 64, 128, or 256"
    self.attn_splits   = int(attn_splits)
    self.spec_mode     = spec_mode.lower()  # "ngram" or "off"
    self.chain_steps   = max(1, min(8, int(chain_steps)))
    self.drafter       = NgramDrafter(max_draft=max_draft, k2_draft=k2_draft, min_n=min_ngram)
    self.verbose       = verbose

    # Tunable kernel parameters (Wave 2 tuned on RTX 5060 Ti sm_120!)
    self.use_gemv        = True
    self.use_gemv_m      = False
    self.use_gemv_lmhead = True
    self.use_fused_multi = True
    self.moe_hybrid_verify = True
    self.moe_m1_ks_gu    = 4
    self.moe_m1_ks_dn    = 3
    self.moe_sng_ks_gu   = 2
    self.moe_sng_ks_dn   = 2
    self.moe_mma_ks_gu   = 2
    self.moe_mma_ks_dn   = 2
    self.moe_mma_dn_tn   = 128

    # Tokenizer & EOS ids
    _tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
    self.tok = _tok.compile() if hasattr(_tok, "compile") else _tok
    eos_cfg = self.cfg.get("eos_token_id", 124900)
    self.eos_ids = set(eos_cfg if isinstance(eos_cfg, list) else [int(eos_cfg)])
    self.eos_ids.add(124895)  # <|endoftext|>
    self.bos_id = int(self.cfg.get("bos_token_id", 124894))

    # Open GPU backend (native CUDA or macOS USB4)
    self.ctx, self.ModCls, self.cc, self.backend_name = gpu_backend.create_backend(
      backend=backend, device_id=device_id
    )
    self.cubin_dir = gpu_backend.resolve_cubin_dir(self.cc)
    self._load_kernels()

    # Alloc & load all weights (100% GPU-resident!)
    self.vram_weights = 0
    self.vram_kv = 0
    self.vram_scratch = 0
    self.vram_prefix = 0
    self._load_weights()
    self._alloc_kv_and_scratch()
    self._init_prefix_cache(prefix_slots=prefix_slots, prefix_max_toks=prefix_max_toks)

    self.graphs: dict = {}
    self.cur_pos = 0
    self.reset_state()

    dt = time.perf_counter() - t0
    tot_gb = (self.vram_weights + self.vram_kv + self.vram_scratch + self.vram_prefix) / 1073741824
    if self.verbose:
      print(
        f"[LFM2.5-24B-A2B] Ready in {dt:.1f}s | VRAM {tot_gb:.3f} GiB "
        f"(weights {self.vram_weights/1073741824:.3f} + {self.max_ctx//1024}K {self.kv_dtype.upper()} KV "
        f"{self.vram_kv/1073741824:.3f} + scratch {self.vram_scratch/1048576:.1f} MiB + "
        f"prefix {self.vram_prefix/1048576:.1f} MiB) | spec={self.spec_mode} | chunk={self.prefill_chunk}",
        flush=True,
      )

  # --------------------------------------------------------------------------
  # Kernel Loading
  # --------------------------------------------------------------------------
  def _load_kernels(self):
    ModCls, d = self.ModCls, self.cubin_dir
    m_ops  = ModCls(self.ctx, (d / "lfm25_ops_sm120.cubin").read_bytes())
    m_attn = ModCls(self.ctx, (d / "lfm25_attn_hd64_sm120.cubin").read_bytes())
    m_mgv  = ModCls(self.ctx, (d / "qwen36_moe_gemv_sm120.cubin").read_bytes())
    m_mgg  = ModCls(self.ctx, (d / "qwen36_moe_grouped_sm120.cubin").read_bytes())
    m_sk   = ModCls(self.ctx, (d / "exl3_splitk_sm120.cubin").read_bytes())
    m_gemv = ModCls(self.ctx, (d / "exl3_gemv_fp32_sm120.cubin").read_bytes())
    self._mods = (m_ops, m_attn, m_mgv, m_mgg, m_sk, m_gemv)

    ko = m_ops.kernels
    self.k_copy_i32    = ko["lfm25_copy_i32"]
    self.k_ingress     = ko["lfm25_ingress_bf16_to_f32"]
    self.k_rmsnorm     = ko["lfm25_rmsnorm_f32_to_f16"]
    self.k_add_rmsnorm = ko["lfm25_add_rmsnorm_f32_to_f16"]
    self.k_add_f32     = ko["lfm25_add_f32"]
    self.k_swiglu      = ko["lfm25_swiglu_f16"]
    self.k_zero_u32    = ko["lfm25_zero_u32"]
    self.k_argmax      = ko["lfm25_argmax_f32"]
    self.k_shortconv   = ko["lfm25_shortconv_f16"]
    self.k_sc_commit   = ko["lfm25_shortconv_commit_all30"]
    self.k_router      = ko["lfm25_moe_router_64_top4"]
    self.k_moe_red     = ko["lfm25_moe_reduce_add_f32"]
    self.k_moe_red_rms = ko["lfm25_moe_reduce_add_rmsnorm_f32_to_f16"]
    self.k_qk_write_q8   = ko["lfm25_qk_norm_rope_kv_write_q8"]
    self.k_qk_write_fp16 = ko["lfm25_qk_norm_rope_kv_write_fp16"]
    self.k_spec_verify = ko["lfm25_spec_verify_greedy"]
    self.k_chain_step  = ko["lfm25_chain_step"]
    self.k_fused_rt_m1 = ko["lfm25_add_rmsnorm_router_64_top4_m1"]
    self.k_sample_top64 = ko["lfm25_sample_top64_f32"]

    ka = m_attn.kernels
    self.k_attn_dec_q8   = ka["lfm25_attn_decode_split_q8"]
    self.k_attn_dec_fp16 = ka["lfm25_attn_decode_split_fp16"]
    self.k_attn_dec_red  = ka["lfm25_attn_decode_reduce"]
    self.k_attn_pf_q8    = ka["lfm25_attn_prefill_q8"]
    self.k_attn_pf_fp16  = ka["lfm25_attn_prefill_fp16"]

    self.k_had128        = m_mgg.kernels["q36_had128_suh_f16"]
    self.k_had128_multi  = m_mgg.kernels["q36_had128_suh_multi_f16"]
    self.k_moe_grp_all   = m_mgg.kernels["q36_moe_group_slots_256"]
    self.k_moe_grp_split = m_mgv.kernels["q36_moe_group_slots_256_split"]
    self.k_moe_m1_swidn  = m_mgv.kernels["lfm25_moe_gemv_m1_swiglu_down_4b_f32"]
    self.k_dense_qkv_m1  = m_mgv.kernels["lfm25_dense_qkv_m1_4b_f16"]

    self.moe_gemv_m1, self.moe_gemv_sng = {}, {}
    self.moe_gemv_m1_du, self.moe_gemv_sng_du = {}, {}
    pat_mm1    = re.compile(r"q36_moe_gemv_m1_kernelILi(\d+)ELb(\d+)E")
    pat_msng   = re.compile(r"q36_moe_gemv_single_kernelILi(\d+)ELb(\d+)E")
    pat_mm1_du = re.compile(r"q36_moe_gemv_m1_gu_dual_kernelILi(\d+)ELb(\d+)E")
    pat_sng_du = re.compile(r"q36_moe_gemv_single_gu_dual_kernelILi(\d+)ELb(\d+)E")
    for nm, k in m_mgv.kernels.items():
      for pat, dst in (
        (pat_mm1, self.moe_gemv_m1), (pat_msng, self.moe_gemv_sng),
        (pat_mm1_du, self.moe_gemv_m1_du), (pat_sng_du, self.moe_gemv_sng_du),
      ):
        m = pat.search(nm)
        if m:
          dst[(int(m.group(1)), bool(int(m.group(2))))] = k

    self.moe_grouped, self.moe_grouped_du = {}, {}
    self.exl3_pm128, self.exl3_pm64, self.exl3_pm16, self.exl3_pm16_multi, self.exl3_m16 = {}, {}, {}, {}, {}
    pat_mg   = re.compile(r"qwen4_moe_grouped_splitk_kernelILi(\d+)ELb0ELb(\d+)ELi2ELi(\d+)E")
    pat_mgdu = re.compile(r"q36_moe_grouped_gu_dual_kernelILi(\d+)ELb(\d+)ELi2ELi(\d+)E")
    pat_p128 = re.compile(r"q36_dense_prehad_m128_kernelILi(\d+)ELb0ELb(\d+)E")
    pat_p64  = re.compile(r"q36_dense_prehad_m64_2cta_kernelILi(\d+)ELb0ELb(\d+)E")
    pat_p16  = re.compile(r"q36_dense_prehad_m16_splitk_kernelILi(\d+)ELb0ELb(\d+)ELi2ELi(\d+)E")
    pat_pmul = re.compile(r"q36_dense_prehad_m16_multi_kernelILi(\d+)ELb(\d+)E")
    pat_m16  = re.compile(r"qwen4_dense_mtile_splitk_kernelILi(\d+)ELb0ELb(\d+)E")
    for nm, k in m_mgg.kernels.items():
      m = pat_mg.search(nm)
      if m: self.moe_grouped[(int(m.group(1)), bool(int(m.group(2))), int(m.group(3)))] = k
      m = pat_mgdu.search(nm)
      if m: self.moe_grouped_du[(int(m.group(1)), bool(int(m.group(2))), int(m.group(3)))] = k
      m = pat_p128.search(nm)
      if m: self.exl3_pm128[(int(m.group(1)), bool(int(m.group(2))))] = k
      m = pat_p64.search(nm)
      if m: self.exl3_pm64[(int(m.group(1)), bool(int(m.group(2))))] = k
      m = pat_p16.search(nm)
      if m: self.exl3_pm16[(int(m.group(1)), bool(int(m.group(2))), int(m.group(3)))] = k
      m = pat_pmul.search(nm)
      if m: self.exl3_pm16_multi[(int(m.group(1)), bool(int(m.group(2))))] = k
      m = pat_m16.search(nm)
      if m: self.exl3_m16[(int(m.group(1)), bool(int(m.group(2))))] = k

    self.exl3_sk = {}
    pat_sk = re.compile(r"exl3_gemm_splitk_kernelILi(\d+)ELb(\d+)ELb(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E")
    for nm, k in m_sk.kernels.items():
      m = pat_sk.search(nm)
      if m:
        self.exl3_sk[(int(m.group(1)), bool(int(m.group(2))), bool(int(m.group(3))), int(m.group(5)), int(m.group(8)))] = k

    self.exl3_gemv = {}
    pat_g1 = re.compile(r"exl3_gemv_fp32_kernelILi(\d+)ELb(\d+)E")
    pat_gm = re.compile(r"exl3_gemv_fp32_kernel_mILi(\d+)ELi(\d+)ELb(\d+)E")
    for nm, k in m_gemv.kernels.items():
      m = pat_g1.search(nm)
      if m: self.exl3_gemv[(int(m.group(1)), 1, bool(int(m.group(2))))] = k
      m = pat_gm.search(nm)
      if m: self.exl3_gemv[(int(m.group(1)), int(m.group(2)), bool(int(m.group(3))))] = k

  # --------------------------------------------------------------------------
  # Weight Loading (100% GPU-resident, low peak host RAM for 16GB Mac mini)
  # --------------------------------------------------------------------------
  def _load_weights(self):
    st = SafetensorsDir(self.model_dir)
    self._alloc_list: list[int] = []

    def alloc_upload(raw: bytes) -> int:
      va = self.ctx.malloc(align256(len(raw)))
      self._alloc_list.append(va)
      self.vram_weights += align256(len(raw))
      self.ctx.write_vram(va, raw, ordered=False)
      return va

    def load_exl3_proj(prefix: str):
      _, _, sh_tr, _, _ = st.info(f"{prefix}.trellis")
      K = sh_tr[0] * 16
      N = sh_tr[1] * 16
      bits = sh_tr[2] // 16
      va_tr = alloc_upload(st.read_raw(f"{prefix}.trellis"))
      va_su = alloc_upload(st.read_raw(f"{prefix}.suh"))
      va_sv = alloc_upload(st.read_raw(f"{prefix}.svh"))
      return (va_tr, va_su, va_sv, K, N, bits)

    # Reusable host buffer for stacking 64 experts per projection (~96 MiB max)
    stage_tr = bytearray(self.E * 128 * 96 * 64 * 2)  # 96 MiB
    stage_su = bytearray(self.E * 2048 * 2)
    stage_sv = bytearray(self.E * 2048 * 2)
    mv_tr = memoryview(stage_tr)
    mv_su = memoryview(stage_su)
    mv_sv = memoryview(stage_sv)

    def load_moe_stack(layer_idx: int, proj: str):
      p0 = f"model.layers.{layer_idx}.feed_forward.experts.0.{proj}"
      _, _, sh_tr, _, nb_tr = st.info(f"{p0}.trellis")
      _, _, _, _, nb_su = st.info(f"{p0}.suh")
      _, _, _, _, nb_sv = st.info(f"{p0}.svh")
      K = sh_tr[0] * 16
      N = sh_tr[1] * 16
      bits = sh_tr[2] // 16
      stride_u16 = nb_tr // 2

      tot_tr = self.E * nb_tr
      tot_su = self.E * nb_su
      tot_sv = self.E * nb_sv
      for ex in range(self.E):
        px = f"model.layers.{layer_idx}.feed_forward.experts.{ex}.{proj}"
        st.read_into(f"{px}.trellis", mv_tr, ex * nb_tr)
        st.read_into(f"{px}.suh",     mv_su, ex * nb_su)
        st.read_into(f"{px}.svh",     mv_sv, ex * nb_sv)

      va_tr = self.ctx.malloc(align256(tot_tr)); self._alloc_list.append(va_tr); self.vram_weights += align256(tot_tr)
      va_su = self.ctx.malloc(align256(tot_su)); self._alloc_list.append(va_su); self.vram_weights += align256(tot_su)
      va_sv = self.ctx.malloc(align256(tot_sv)); self._alloc_list.append(va_sv); self.vram_weights += align256(tot_sv)
      self.ctx.write_vram(va_tr, mv_tr[:tot_tr], ordered=False)
      self.ctx.write_vram(va_su, mv_su[:tot_su], ordered=False)
      self.ctx.write_vram(va_sv, mv_sv[:tot_sv], ordered=False)
      return (va_tr, va_su, va_sv, K, N, bits, stride_u16)

    t0 = time.perf_counter()
    # Embeddings & final norm & lm_head
    self.w_embed    = alloc_upload(st.read_raw("model.embed_tokens.weight"))
    self.w_emb_norm = alloc_upload(st.read_raw("model.embedding_norm.weight"))
    self.w_lm_head  = load_exl3_proj("lm_head")

    self.layers: list[dict] = []
    for l in range(self.L):
      lp = f"model.layers.{l}"
      ld: dict = {
        "type": self.layer_types[l],
        "op_norm": alloc_upload(st.read_raw(f"{lp}.operator_norm.weight")),
        "ffn_norm": alloc_upload(st.read_raw(f"{lp}.ffn_norm.weight")),
      }
      if ld["type"] == "conv":
        ld["conv_idx"] = self.conv_idx[l]
        ld["in_proj"]  = load_exl3_proj(f"{lp}.conv.in_proj")
        ld["out_proj"] = load_exl3_proj(f"{lp}.conv.out_proj")
        ld["conv_w"]   = alloc_upload(st.read_raw(f"{lp}.conv.conv.weight"))
      else:
        ld["attn_idx"] = self.attn_idx[l]
        ld["q_proj"]   = load_exl3_proj(f"{lp}.self_attn.q_proj")
        ld["k_proj"]   = load_exl3_proj(f"{lp}.self_attn.k_proj")
        ld["v_proj"]   = load_exl3_proj(f"{lp}.self_attn.v_proj")
        ld["out_proj"] = load_exl3_proj(f"{lp}.self_attn.out_proj")
        ld["q_norm"]   = alloc_upload(st.read_raw(f"{lp}.self_attn.q_layernorm.weight"))
        ld["k_norm"]   = alloc_upload(st.read_raw(f"{lp}.self_attn.k_layernorm.weight"))

      if l < self.NUM_DENSE:
        ld["is_moe"] = False
        ld["w1"] = load_exl3_proj(f"{lp}.feed_forward.w1")
        ld["w3"] = load_exl3_proj(f"{lp}.feed_forward.w3")
        ld["w2"] = load_exl3_proj(f"{lp}.feed_forward.w2")
      else:
        ld["is_moe"] = True
        ld["gate"] = alloc_upload(st.read_raw(f"{lp}.feed_forward.gate.weight"))
        ld["expert_bias"] = alloc_upload(st.read_raw(f"{lp}.feed_forward.expert_bias"))
        ld["w1"] = load_moe_stack(l, "w1")
        ld["w3"] = load_moe_stack(l, "w3")
        ld["w2"] = load_moe_stack(l, "w2")
      self.layers.append(ld)
      if self.verbose and ((l + 1) % 10 == 0 or l == self.L - 1):
        print(f"  loaded {l+1}/{self.L} layers ({self.vram_weights/1073741824:.2f} GiB, {time.perf_counter()-t0:.1f}s)", flush=True)

    self.ctx.synchronize()
    st.close()
    del mv_tr, mv_su, mv_sv, stage_tr, stage_su, stage_sv

  # --------------------------------------------------------------------------
  # KV Cache, ShortConv States, and Scratch Allocation
  # --------------------------------------------------------------------------
  def _alloc_kv_and_scratch(self):
    def alloc_kv(n: int) -> int:
      sz = align256(n)
      va = self.ctx.malloc(sz)
      self._alloc_list.append(va)
      self.vram_kv += sz
      return va

    def alloc_sc(n: int) -> int:
      sz = align256(n)
      va = self.ctx.malloc(sz)
      self._alloc_list.append(va)
      self.vram_scratch += sz
      return va

    # Paged KV cache for 10 full-attention layers
    self.kv_layers: list[dict] = []
    if self.kv_dtype == "q8":
      self.page_q_bytes = self.NKV * self.PAGE_SZ * self.HD        # 16,384 B/page
      self.page_s_bytes = self.NKV * self.PAGE_SZ * 2              # 512 B/page
      for _ in range(self.N_ATTN):
        self.kv_layers.append({
          "kq": alloc_kv(self.max_pages * self.page_q_bytes),
          "ks": alloc_kv(self.max_pages * self.page_s_bytes),
          "vq": alloc_kv(self.max_pages * self.page_q_bytes),
          "vs": alloc_kv(self.max_pages * self.page_s_bytes),
        })
    else:
      self.page_f16_bytes = self.NKV * self.PAGE_SZ * self.HD * 2  # 32,768 B/page
      for _ in range(self.N_ATTN):
        self.kv_layers.append({
          "kf": alloc_kv(self.max_pages * self.page_f16_bytes),
          "vf": alloc_kv(self.max_pages * self.page_f16_bytes),
        })

    # Identity page table [0..max_pages-1]
    pt = np.arange(self.max_pages, dtype=np.int32)
    self.d_page_table = alloc_kv(pt.nbytes)
    self.ctx.write_vram(self.d_page_table, pt.tobytes())

    # 30 ShortConv FP32 states [30, 2*H] + M=8 snapshots [30, 8, 2*H]
    self.conv_state_stride = 2 * self.H * 4  # 16,384 B per conv layer
    self.conv_snap_stride  = 8 * self.conv_state_stride  # 131,072 B per conv layer
    self.d_conv_states = alloc_kv(self.N_CONV * self.conv_state_stride)
    self.d_conv_snaps  = alloc_sc(self.N_CONV * self.conv_snap_stride)

    # Mapped IO buffer (128 KiB): [0]=pos, [4..4+4*M]=tok_ids[0..M-1]
    self.d_io_va, self.d_io_off = self.ctx.mapped_alloc(128 * 1024)

    Mmax = max(self.prefill_chunk, 8)
    self.s = {
      "d_state":   alloc_sc((1 + Mmax) * 4),  # [0]=pos, [1..Mmax]=tok_ids
      "out_state": alloc_sc(64),              # [0]=pos, [1]=n_acc, [2]=next_tok, [3..10]=pred_ids
      "pred_ids":  alloc_sc(16 * 4),
      "h":         alloc_sc(Mmax * self.H * 4),
      "delta":     alloc_sc(Mmax * self.H * 4),
      "x_norm":    alloc_sc(Mmax * self.H * 2),
      "bcx":       alloc_sc(Mmax * 3 * self.H * 2),
      "conv_y":    alloc_sc(Mmax * self.H * 2),
      "q_raw":     alloc_sc(Mmax * self.NQ * self.HD * 2),
      "k_raw":     alloc_sc(Mmax * self.NKV * self.HD * 2),
      "v_raw":     alloc_sc(Mmax * self.NKV * self.HD * 2),
      "q_rot":     alloc_sc(Mmax * self.NQ * self.HD * 2),
      "attn_out":  alloc_sc(Mmax * self.NQ * self.HD * 2),
      "part_m":    alloc_sc(8 * self.NQ * self.attn_splits * 4),
      "part_l":    alloc_sc(8 * self.NQ * self.attn_splits * 4),
      "part_o":    alloc_sc(8 * self.NQ * self.attn_splits * self.HD * 4),
      "ff_g":      alloc_sc(Mmax * self.I_DENSE * 2),
      "ff_u":      alloc_sc(Mmax * self.I_DENSE * 2),
      "moe_ids":   alloc_sc(Mmax * self.TOP_K * 4),
      "moe_w":     alloc_sc(Mmax * self.TOP_K * 4),
      "router_tmp": alloc_sc(256 * 4),
      "samp_cfg":   alloc_sc(64),
      "moe_g":     alloc_sc(Mmax * self.TOP_K * self.I_MOE * 2),
      "moe_u":     alloc_sc(Mmax * self.TOP_K * self.I_MOE * 2),
      "moe_out":   alloc_sc(Mmax * self.TOP_K * self.H * 4),
      "moe_gmeta": alloc_sc((1 + 3 * 384 + 1024 + 16) * 4),
      "moe_smeta": alloc_sc(512 * 4),
      "moe_mmeta": alloc_sc((1 + 3 * 384 + 1024 + 16) * 4),
      "x_had":     alloc_sc(Mmax * self.I_DENSE * 2),
      "x_had_1":   alloc_sc(16 * self.H * 2),
      "x_had_2":   alloc_sc(16 * self.H * 2),
      "logits":    alloc_sc(8 * self.V * 4),
      "locks":     alloc_sc(32 * 1024 * 1024),
      "gemv_ws":   alloc_sc(16 * 1024 * 1024),
    }
    self.s["d_pos"]  = self.s["d_state"]
    self.s["d_toks"] = self.s["d_state"] + 4
    self.ctx.write_vram(self.s["locks"], bytes(65536))
    self.ctx.write_vram(self.s["gemv_ws"], bytes(65536))
    self.ctx.write_vram(self.s["router_tmp"], bytes(256 * 4))
    self.ctx.synchronize()

  # --------------------------------------------------------------------------
  # Multi-Slot GPU Prefix Cache (pure D2D VRAM snapshots!)
  # --------------------------------------------------------------------------
  def _init_prefix_cache(self, prefix_slots: int, prefix_max_toks: int):
    self.prefix_slots: list[dict] = []
    self.prefix_max_pages = min(self.max_pages, (int(prefix_max_toks) + self.PAGE_SZ - 1) // self.PAGE_SZ)
    if prefix_slots <= 0 or self.prefix_max_pages <= 0:
      return
    for _ in range(int(prefix_slots)):
      slot: dict = {"tokens": [], "lru": 0, "kv": [], "conv": 0}
      sz_c = align256(self.N_CONV * self.conv_state_stride)
      slot["conv"] = self.ctx.malloc(sz_c); self._alloc_list.append(slot["conv"]); self.vram_prefix += sz_c
      for _al in range(self.N_ATTN):
        if self.kv_dtype == "q8":
          sq = align256(self.prefix_max_pages * self.page_q_bytes)
          ss = align256(self.prefix_max_pages * self.page_s_bytes)
          d = {
            "kq": self.ctx.malloc(sq), "ks": self.ctx.malloc(ss),
            "vq": self.ctx.malloc(sq), "vs": self.ctx.malloc(ss),
          }
          for va in d.values(): self._alloc_list.append(va)
          self.vram_prefix += 2 * (sq + ss)
        else:
          sf = align256(self.prefix_max_pages * self.page_f16_bytes)
          d = {"kf": self.ctx.malloc(sf), "vf": self.ctx.malloc(sf)}
          for va in d.values(): self._alloc_list.append(va)
          self.vram_prefix += 2 * sf
        slot["kv"].append(d)
      self.prefix_slots.append(slot)
    self._prefix_tick = 0

  def _prefix_copy_pairs(self, slot: dict, n_pages: int, to_slot: bool) -> list[tuple[int, int, int]]:
    pairs = []
    c_bytes = self.N_CONV * self.conv_state_stride
    pairs.append((slot["conv"], self.d_conv_states, c_bytes) if to_slot else (self.d_conv_states, slot["conv"], c_bytes))
    for al in range(self.N_ATTN):
      a_live = self.kv_layers[al]
      a_slot = slot["kv"][al]
      if self.kv_dtype == "q8":
        bq = n_pages * self.page_q_bytes
        bs = n_pages * self.page_s_bytes
        for k, nb in (("kq", bq), ("ks", bs), ("vq", bq), ("vs", bs)):
          pairs.append((a_slot[k], a_live[k], nb) if to_slot else (a_live[k], a_slot[k], nb))
      else:
        bf = n_pages * self.page_f16_bytes
        for k in ("kf", "vf"):
          pairs.append((a_slot[k], a_live[k], bf) if to_slot else (a_live[k], a_slot[k], bf))
    return pairs

  def _match_prefix(self, token_ids: list[int]) -> tuple[dict | None, int]:
    best_slot, best_n = None, 0
    for sl in self.prefix_slots:
      stoks = sl["tokens"]
      if not stoks or len(stoks) >= len(token_ids):
        continue
      # Exact full-slot prefix match (ShortConv state is exact only at the stored boundary!)
      n = len(stoks)
      if n > best_n and token_ids[:n] == stoks:
        best_slot, best_n = sl, n
    return best_slot, best_n

  def _save_prefix(self, token_ids: list[int]):
    if not self.prefix_slots:
      return
    n = len(token_ids)
    n_pages = (n + self.PAGE_SZ - 1) // self.PAGE_SZ
    if n < 32 or n_pages > self.prefix_max_pages:
      return
    # Avoid duplicating an already-saved identical prefix
    for sl in self.prefix_slots:
      if sl["tokens"] == token_ids:
        self._prefix_tick += 1
        sl["lru"] = self._prefix_tick
        return
    slot = min(self.prefix_slots, key=lambda x: x["lru"])
    gpu_backend.d2d_batch(self.ctx, self._prefix_copy_pairs(slot, n_pages, to_slot=True))
    self._prefix_tick += 1
    slot["tokens"] = list(token_ids)
    slot["lru"] = self._prefix_tick

  def reset_state(self):
    self.ctx.write_vram(self.d_conv_states, bytes(self.N_CONV * self.conv_state_stride))
    self.cur_pos = 0

  # --------------------------------------------------------------------------
  # Linear Dispatchers (Dense EXL3 + 64E Top-4 MoE)
  # --------------------------------------------------------------------------
  def _exl3_dense(self, proj, d_A: int, d_C: int, M: int, fp32_out: bool, ksplit: int = 0):
    va_tr, va_su, va_sv, K, N, bits = proj

    # 1. Prefill M >= 64: Pre-Hadamarded M128 / M64 Tensor Core
    if M >= 64 and (bits, fp32_out) in self.exl3_pm128:
      d_Ah = self.s["x_had"]
      self.ctx.launch(self.k_had128, (K // 128, (M + 1) // 2, 1), (32, 1, 1), 0,
                      struct.pack("<QQQii", d_A, va_su, d_Ah, M, K))
      if M >= 128 and N >= 1024:
        k = self.exl3_pm128[(bits, fp32_out)]
        smem = exl3_prehad_m128_smem_bytes(bits)
        self.ctx.launch(k, ((N // 128) * ((M + 127) // 128), 1, 1), (256, 1, 1), smem,
                        struct.pack("<QQQiii4xQ", d_Ah, va_tr, d_C, M, K, N, va_sv))
      else:
        k = self.exl3_pm64[(bits, fp32_out)]
        smem = exl3_prehad_m64_smem_bytes(bits)
        self.ctx.launch(k, ((N // 128) * ((M + 63) // 64), 1, 1), (256, 1, 1), smem,
                        struct.pack("<QQQiii4xQ", d_Ah, va_tr, d_C, M, K, N, va_sv))
      return

    # 2. Mid-batch M > 16
    if M > 16 and (bits, fp32_out) in self.exl3_m16:
      k = self.exl3_m16[(bits, fp32_out)]
      smem = exl3_smem_bytes(128, bits)
      self.ctx.launch(k, ((N // 128) * ((M + 15) // 16), 1, 1), (128, 1, 1), smem,
                      struct.pack("<QQQiii4xQQQ", d_A, va_tr, d_C, M, K, N, self.s["locks"], va_su, va_sv))
      return

    # 3. M == 1 (or optional M in {2, 4}): Blackwell FP32 GEMV
    allow_m1 = self.use_gemv and M == 1 and (N <= 50000 or self.use_gemv_lmhead) and ((bits, 1, fp32_out) in self.exl3_gemv)
    allow_mm = self.use_gemv and self.use_gemv_m and (M in (2, 4)) and ((bits, M, fp32_out) in self.exl3_gemv)
    if allow_m1 or allow_mm:
      kfp = self.exl3_gemv[(bits, M, fp32_out)]
      nb128, kc = N // 128, K // 128
      if N > 50000:
        ks = 1
      elif ksplit > 0:
        ks = ksplit
      elif N >= 4096:
        ks = 4
      else:
        ks = max(1, min(kc, (72 + nb128 - 1) // max(1, nb128)))
      ks = min(ks, kc)
      extra = (256 * 4) if bits <= 4 else (4 * 4 * (2 * 8 * bits) * 4)
      while ks < kc and (M * ((kc + ks - 1) // ks) * 128 * 4 + extra) > 46080:
        ks += 1
      mkc = (kc + ks - 1) // ks
      sm = M * mkc * 128 * 4 + extra
      ws_ok = (ks == 1) or ((ks * M * N * 4) < (15 * 1024 * 1024))
      if sm <= 48128 and ws_ok:
        self.ctx.launch(kfp, (nb128 * ks, 1, 1), (128, 1, 1), sm,
                        struct.pack("<QQQQQQQiii", d_A, va_tr, d_C, va_su, 0, va_sv, self.s["gemv_ws"], K, N, ks))
        return

    # 4. M <= 16: Pre-Hadamarded Split-K MMA
    tn = 256 if (N % 256 == 0 and N >= 4096 and (bits, fp32_out, 256) in self.exl3_pm16) else 128
    if (bits, fp32_out, tn) in self.exl3_pm16:
      d_Ah = self.s["x_had"]
      self.ctx.launch(self.k_had128, (K // 128, (M + 1) // 2, 1), (32, 1, 1), 0,
                      struct.pack("<QQQii", d_A, va_su, d_Ah, M, K))
      k = self.exl3_pm16[(bits, fp32_out, tn)]
      ntiles, kc = N // tn, K // 128
      if ksplit > 0:
        ks = ksplit
      elif N > 50000:
        ks = 1
      elif N >= 4096:
        ks = min(kc, 4)
      else:
        ks = max(1, min(kc, (72 + ntiles - 1) // ntiles))
      smem = exl3_prehad_m16_smem_bytes(tn, bits)
      self.ctx.launch(k, (ntiles, 1, ks), (128, 1, 1), smem,
                      struct.pack("<QQQiii4xQQ", d_Ah, va_tr, d_C, M, K, N, self.s["locks"], va_sv))
      return

    tn = 128
    k = self.exl3_sk[(bits, False, fp32_out, tn, 128)]
    ntiles, kc = N // tn, K // 128
    ks = ksplit if ksplit > 0 else (1 if N > 50000 else min(kc, 4))
    smem = exl3_smem_bytes(tn, bits)
    self.ctx.launch(k, (ntiles, 1, ks), (128, 1, 1), smem,
                    struct.pack("<QQQiiiIQQQQ", d_A, va_tr, d_C, M, K, N, 0, self.s["locks"], va_su, 0, va_sv))

  def _exl3_dense_multi(self, projs_and_outs: list, d_A: int, M: int, fp32_out: bool):
    # Wave 4: Fused M=1 4-bit Q+K+V or W1+W3 GEMV in ONE launch!
    if M == 1 and (not fp32_out) and self.use_gemv and self.use_fused_multi and projs_and_outs[0][0][5] == 4:
      n_mats = len(projs_and_outs)
      p0, c0 = projs_and_outs[0]
      p1, c1 = projs_and_outs[1]
      p2, c2 = projs_and_outs[2] if n_mats == 3 else (p1, c1)
      K = p0[3]
      n0, n1, n2 = p0[4], p1[4], (p2[4] if n_mats == 3 else 0)
      tot_tiles = (n0 + n1 + n2) // 128
      kc = K // 128
      ks = 2 if tot_tiles >= 72 else max(1, min(kc, (144 + tot_tiles - 1) // tot_tiles))
      smem = (((kc + ks - 1) // ks) * 512) + 3072
      self.ctx.launch(
        self.k_dense_qkv_m1, (tot_tiles * ks, 1, 1), (128, 1, 1), smem,
        struct.pack("<QQQQQi4xQQQQi4xQQQQi4xQii",
                    d_A,
                    p0[0], c0, p0[1], p0[2], n0,
                    p1[0], c1, p1[1], p1[2], n1,
                    p2[0], c2, p2[1], p2[2], n2,
                    self.s["gemv_ws"], K, ks),
      )
      return
    if (not self.use_fused_multi) or M > 16 or (M == 1 and self.use_gemv):
      for proj, d_C in projs_and_outs:
        self._exl3_dense(proj, d_A, d_C, M, fp32_out=fp32_out)
      return
    bits = projs_and_outs[0][0][5]
    K    = projs_and_outs[0][0][3]
    if (bits, fp32_out) not in self.exl3_pm16_multi:
      for proj, d_C in projs_and_outs:
        self._exl3_dense(proj, d_A, d_C, M, fp32_out=fp32_out)
      return
    s = self.s
    n_mats = len(projs_and_outs)
    ah_bufs = (s["x_had"], s["x_had_1"], s["x_had_2"])
    p0, c0 = projs_and_outs[0]
    p1, c1 = projs_and_outs[1]
    p2, c2 = projs_and_outs[2] if n_mats == 3 else (p1, c1)
    n0, n1, n2 = p0[4], p1[4], (p2[4] if n_mats == 3 else 0)
    tot_tiles = (n0 + n1 + n2) // 128
    kc = K // 128
    ks = 1 if tot_tiles >= 72 else max(1, min(kc, (72 + tot_tiles - 1) // tot_tiles))
    self.ctx.launch(self.k_had128_multi, (K // 128, (M + 1) // 2, n_mats), (32, 1, 1), 0,
                    struct.pack("<QQQQQQQii", d_A, p0[1], ah_bufs[0], p1[1], ah_bufs[1], p2[1], ah_bufs[2], M, K))
    k = self.exl3_pm16_multi[(bits, fp32_out)]
    smem = exl3_prehad_m16_smem_bytes(128, bits)
    self.ctx.launch(k, (tot_tiles, 1, ks), (128, 1, 1), smem,
                    struct.pack("<QQQQi4xQQQQi4xQQQQiii4xQ",
                                ah_bufs[0], p0[0], c0, p0[2], n0,
                                ah_bufs[1], p1[0], c1, p1[2], n1,
                                ah_bufs[2], p2[0], c2, p2[2], n2,
                                M, K, s["locks"]))

  def _emit_moe_gu_dual(self, moe_g, moe_u, d_A: int, d_Cg: int, d_Cu: int, M: int):
    va_trg, va_sug, va_svg, K, N, bits, stride_u16 = moe_g
    va_tru, va_suu, va_svu, _, _, _, _ = moe_u
    s = self.s

    if M == 1:
      k = self.moe_gemv_m1_du[(bits, False)]
      ks = min(K // 128, self.moe_m1_ks_gu)
      nb128 = N // 128
      smem = (((K // 128) + ks - 1) // ks) * 512 + 3072
      self.ctx.launch(k, (self.TOP_K * nb128 * ks, 2, 1), (128, 1, 1), smem,
                      struct.pack("<QQQQQQQQQQQQiiii", d_A, va_trg, va_tru, d_Cg, d_Cu, s["moe_ids"],
                                  va_sug, va_suu, va_svg, va_svu, s["gemv_ws"], stride_u16,
                                  self.TOP_K, K, N, ks))
      return

    if M <= 8 and self.moe_hybrid_verify:
      max_singles = M * self.TOP_K
      k_sng = self.moe_gemv_sng_du[(bits, False)]
      ks_s = min(K // 128, self.moe_sng_ks_gu)
      smem_s = (((K // 128) + ks_s - 1) // ks_s) * 512 + 3072
      self.ctx.launch(k_sng, (max_singles * (N // 128) * ks_s, 2, 1), (128, 1, 1), smem_s,
                      struct.pack("<QQQQQQQQQQQQiiiii", d_A, va_trg, va_tru, d_Cg, d_Cu, s["moe_smeta"],
                                  va_sug, va_suu, va_svg, va_svu, s["gemv_ws"], stride_u16,
                                  max_singles, self.TOP_K, K, N, ks_s))
      max_multi = M * (self.TOP_K // 2)
      k_mma = self.moe_grouped_du[(bits, False, 128)]
      ks_m = min(K // 128, self.moe_mma_ks_gu)
      smem_m = exl3_smem_bytes(128, bits)
      self.ctx.launch(k_mma, (2 * max_multi * (N // 128), 1, ks_m), (128, 1, 1), smem_m,
                      struct.pack("<QQQQQQiii4xQQQQQQ", d_A, va_trg, va_tru, d_Cg, d_Cu, s["moe_mmeta"],
                                  self.TOP_K, K, N, stride_u16, s["locks"], va_sug, va_suu, va_svg, va_svu))
      return

    n_slots = M * self.TOP_K
    max_grps = min(n_slots, 384)
    k_mma = self.moe_grouped_du[(bits, False, 128)]
    ks_m = 1 if M >= 32 else min(K // 128, 2)
    smem_m = exl3_smem_bytes(128, bits)
    self.ctx.launch(k_mma, (2 * max_grps * (N // 128), 1, ks_m), (128, 1, 1), smem_m,
                    struct.pack("<QQQQQQiii4xQQQQQQ", d_A, va_trg, va_tru, d_Cg, d_Cu, s["moe_gmeta"],
                                self.TOP_K, K, N, stride_u16, s["locks"], va_sug, va_suu, va_svg, va_svu))

  def _emit_moe_down(self, moe_spec, d_A: int, d_C: int, M: int):
    va_tr, va_su, va_sv, K, N, bits, stride_u16 = moe_spec
    s = self.s

    if M == 1:
      k = self.moe_gemv_m1[(bits, True)]
      ks = min(K // 128, self.moe_m1_ks_dn)
      nb128 = N // 128
      smem = (((K // 128) + ks - 1) // ks) * 512 + 3072
      self.ctx.launch(k, (self.TOP_K * nb128 * ks, 1, 1), (128, 1, 1), smem,
                      struct.pack("<QQQQQQQQiiiii", d_A, va_tr, d_C, s["moe_ids"], va_su, va_sv,
                                  s["gemv_ws"], stride_u16, self.TOP_K, 1, K, N, ks))
      return

    if M <= 8 and self.moe_hybrid_verify:
      max_singles = M * self.TOP_K
      k_sng = self.moe_gemv_sng[(bits, True)]
      ks_s = min(K // 128, self.moe_sng_ks_dn)
      smem_s = (((K // 128) + ks_s - 1) // ks_s) * 512 + 3072
      self.ctx.launch(k_sng, (max_singles * (N // 128) * ks_s, 1, 1), (128, 1, 1), smem_s,
                      struct.pack("<QQQQQQQQiiiiii", d_A, va_tr, d_C, s["moe_smeta"], va_su, va_sv,
                                  s["gemv_ws"], stride_u16, max_singles, self.TOP_K, 1, K, N, ks_s))
      max_multi = M * (self.TOP_K // 2)
      tn = self.moe_mma_dn_tn if (bits, True, self.moe_mma_dn_tn) in self.moe_grouped else 128
      k_mma = self.moe_grouped[(bits, True, tn)]
      ks_m = min(K // 128, self.moe_mma_ks_dn)
      smem_m = exl3_smem_bytes(tn, bits)
      self.ctx.launch(k_mma, (max_multi * (N // tn), 1, ks_m), (128, 1, 1), smem_m,
                      struct.pack("<QQQQiiiiQQQQ", d_A, va_tr, d_C, s["moe_mmeta"], self.TOP_K,
                                  1, K, N, stride_u16, s["locks"], va_su, va_sv))
      return

    n_slots = M * self.TOP_K
    max_grps = min(n_slots, 384)
    tn = 256 if (M >= 64 and (bits, True, 256) in self.moe_grouped) else 128
    k_mma = self.moe_grouped[(bits, True, tn)]
    ks_m = 1
    smem_m = exl3_smem_bytes(tn, bits)
    self.ctx.launch(k_mma, (max_grps * (N // tn), 1, ks_m), (128, 1, 1), smem_m,
                    struct.pack("<QQQQiiiiQQQQ", d_A, va_tr, d_C, s["moe_gmeta"], self.TOP_K,
                                1, K, N, stride_u16, s["locks"], va_su, va_sv))

  # --------------------------------------------------------------------------
  # Full 40-Layer Forward Graph Builder
  # --------------------------------------------------------------------------
  def _emit_forward_body(self, M: int, do_logits: bool, last_row_only: bool, is_spec_verify: bool, use_sampler: bool = False):
    s = self.s
    H, eps = self.H, self.RMS_EPS

    # 1. GPU BF16 Embedding Ingress + Layer 0 operator_norm
    self.ctx.launch(self.k_ingress, (M, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQi", self.w_embed, s["d_toks"], s["h"], H))
    self.ctx.launch(self.k_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                    struct.pack("<QQQif", s["h"], self.layers[0]["op_norm"], s["x_norm"], H, eps))

    # 2. All 40 Decoder Layers
    for l in range(self.L):
      ld = self.layers[l]
      next_norm = self.layers[l + 1]["op_norm"] if (l + 1 < self.L) else self.w_emb_norm

      # --- Token Mixer ---
      if ld["type"] == "conv":
        cl = ld["conv_idx"]
        self._exl3_dense(ld["in_proj"], s["x_norm"], s["bcx"], M, fp32_out=False, ksplit=3 if M == 1 else 0)
        st_va = self.d_conv_states + cl * self.conv_state_stride
        sn_va = (self.d_conv_snaps + cl * self.conv_snap_stride) if is_spec_verify else 0
        self.ctx.launch(self.k_shortconv, ((H + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQii", s["bcx"], ld["conv_w"], st_va, sn_va, s["conv_y"], M, H))
        self._exl3_dense(ld["out_proj"], s["conv_y"], s["delta"], M, fp32_out=True, ksplit=8 if M == 1 else 0)
      else:
        al = ld["attn_idx"]
        kv = self.kv_layers[al]
        self._exl3_dense_multi(
          [(ld["q_proj"], s["q_raw"]), (ld["k_proj"], s["k_raw"]), (ld["v_proj"], s["v_raw"])],
          s["x_norm"], M, fp32_out=False,
        )
        if self.kv_dtype == "q8":
          self.ctx.launch(
            self.k_qk_write_q8, (M, 40, 1), (32, 1, 1), 0,
            struct.pack("<QQQQQQQQQQQQff", s["q_raw"], s["k_raw"], s["v_raw"],
                        ld["q_norm"], ld["k_norm"], s["q_rot"],
                        kv["kq"], kv["ks"], kv["vq"], kv["vs"],
                        self.d_page_table, s["d_pos"], self.ROPE_THETA, eps),
          )
          if M <= 8:
            self.ctx.launch(
              self.k_attn_dec_q8, (self.attn_splits, self.NKV, M), (128, 1, 1), 0,
              struct.pack("<QQQQQQQQQQi", s["q_rot"], kv["kq"], kv["ks"], kv["vq"], kv["vs"],
                          self.d_page_table, s["d_pos"], s["part_m"], s["part_l"], s["part_o"], self.attn_splits),
            )
            self.ctx.launch(
              self.k_attn_dec_red, (self.NQ, M, 1), (64, 1, 1), 0,
              struct.pack("<QQQQi", s["part_m"], s["part_l"], s["part_o"], s["attn_out"], self.attn_splits),
            )
          else:
            self.ctx.launch(
              self.k_attn_pf_q8, ((M + 15) // 16, self.NKV, 1), (128, 1, 1), 0,
              struct.pack("<QQQQQQQQi", s["q_rot"], kv["kq"], kv["ks"], kv["vq"], kv["vs"],
                          self.d_page_table, s["d_pos"], s["attn_out"], M),
            )
        else:
          self.ctx.launch(
            self.k_qk_write_fp16, (M, 40, 1), (32, 1, 1), 0,
            struct.pack("<QQQQQQQQQQff", s["q_raw"], s["k_raw"], s["v_raw"],
                        ld["q_norm"], ld["k_norm"], s["q_rot"],
                        kv["kf"], kv["vf"],
                        self.d_page_table, s["d_pos"], self.ROPE_THETA, eps),
          )
          if M <= 8:
            self.ctx.launch(
              self.k_attn_dec_fp16, (self.attn_splits, self.NKV, M), (128, 1, 1), 0,
              struct.pack("<QQQQQQQQi", s["q_rot"], kv["kf"], kv["vf"],
                          self.d_page_table, s["d_pos"], s["part_m"], s["part_l"], s["part_o"], self.attn_splits),
            )
            self.ctx.launch(
              self.k_attn_dec_red, (self.NQ, M, 1), (64, 1, 1), 0,
              struct.pack("<QQQQi", s["part_m"], s["part_l"], s["part_o"], s["attn_out"], self.attn_splits),
            )
          else:
            self.ctx.launch(
              self.k_attn_pf_fp16, ((M + 15) // 16, self.NKV, 1), (128, 1, 1), 0,
              struct.pack("<QQQQQQi", s["q_rot"], kv["kf"], kv["vf"],
                          self.d_page_table, s["d_pos"], s["attn_out"], M),
            )
        self._exl3_dense(ld["out_proj"], s["attn_out"], s["delta"], M, fp32_out=True, ksplit=8 if M == 1 else 0)

      # --- Residual Add + FFN Norm (+ Fused 64-CTA MoE Router for M=1!) ---
      if not ld["is_moe"]:
        self.ctx.launch(self.k_add_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQif", s["h"], s["delta"], ld["ffn_norm"], s["x_norm"], H, eps))
        self._exl3_dense_multi([(ld["w1"], s["ff_g"]), (ld["w3"], s["ff_u"])], s["x_norm"], M, fp32_out=False)
        n_ff = M * self.I_DENSE
        self.ctx.launch(self.k_swiglu, ((n_ff + 255) // 256, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQi", s["ff_g"], s["ff_u"], s["ff_g"], n_ff))
        self._exl3_dense(ld["w2"], s["ff_g"], s["delta"], M, fp32_out=True)
        self.ctx.launch(self.k_add_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQif", s["h"], s["delta"], next_norm, s["x_norm"], H, eps))
      else:
        if M == 1:
          self.ctx.launch(self.k_fused_rt_m1, (64, 1, 1), (128, 1, 1), 0,
                          struct.pack("<QQQQQQQQQif", s["h"], s["delta"], ld["ffn_norm"], s["x_norm"],
                                      ld["gate"], ld["expert_bias"], s["router_tmp"],
                                      s["moe_ids"], s["moe_w"], H, eps))
        else:
          self.ctx.launch(self.k_add_rmsnorm, (M, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQQif", s["h"], s["delta"], ld["ffn_norm"], s["x_norm"], H, eps))
          self.ctx.launch(self.k_router, (M, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQQQi", s["x_norm"], ld["gate"], ld["expert_bias"], s["moe_ids"], s["moe_w"], H))
          if M <= 8 and self.moe_hybrid_verify:
            self.ctx.launch(self.k_moe_grp_split, (1, 1, 1), (256, 1, 1), 0,
                            struct.pack("<QQQi", s["moe_ids"], s["moe_smeta"], s["moe_mmeta"], M * self.TOP_K))
          else:
            self.ctx.launch(self.k_moe_grp_all, (1, 1, 1), (256, 1, 1), 0,
                            struct.pack("<QQi", s["moe_ids"], s["moe_gmeta"], M * self.TOP_K))
        self._emit_moe_gu_dual(ld["w1"], ld["w3"], s["x_norm"], s["moe_g"], s["moe_u"], M)
        if M == 1:
          va_tr, va_su, va_sv, K_d, N_d, _b_d, stride_u16 = ld["w2"]
          ks_d = min(K_d // 128, self.moe_m1_ks_dn)
          smem_d = (((K_d // 128) + ks_d - 1) // ks_d) * 512 + 3072
          self.ctx.launch(
            self.k_moe_m1_swidn, (self.TOP_K * (N_d // 128) * ks_d, 1, 1), (128, 1, 1), smem_d,
            struct.pack("<QQQQQQQQQiiii", s["moe_g"], s["moe_u"], va_tr, s["moe_out"], s["moe_ids"],
                        va_su, va_sv, s["gemv_ws"], stride_u16, self.TOP_K, K_d, N_d, ks_d),
          )
        else:
          n_mg = M * self.TOP_K * self.I_MOE
          self.ctx.launch(self.k_swiglu, ((n_mg + 255) // 256, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQi", s["moe_g"], s["moe_u"], s["moe_g"], n_mg))
          self._emit_moe_down(ld["w2"], s["moe_g"], s["moe_out"], M)
        self.ctx.launch(self.k_moe_red_rms, (M, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQQQQif", s["h"], s["moe_out"], s["moe_w"], next_norm, s["x_norm"], H, eps))

    # 3. LM Head + Argmax (+ Spec Verify + ShortConv Commit)
    if do_logits:
      if last_row_only:
        x_last = s["x_norm"] + (M - 1) * H * 2
        self._exl3_dense(self.w_lm_head, x_last, s["logits"], 1, fp32_out=True)
        self.ctx.launch(self.k_argmax, (1, 1, 1), (256, 1, 1), 0,
                        struct.pack("<QQii", s["logits"], s["pred_ids"], self.V, self.V))
      else:
        self._exl3_dense(self.w_lm_head, s["x_norm"], s["logits"], M, fp32_out=True)
        if use_sampler and M == 1:
          self.ctx.launch(self.k_sample_top64, (1, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQQQi", s["logits"], s["pred_ids"], s["samp_cfg"], s["d_pos"], self.V))
        else:
          self.ctx.launch(self.k_argmax, (M, 1, 1), (256, 1, 1), 0,
                          struct.pack("<QQii", s["logits"], s["pred_ids"], self.V, self.V))
        if is_spec_verify:
          self.ctx.launch(self.k_spec_verify, (1, 1, 1), (1, 1, 1), 0,
                          struct.pack("<QQQi", s["d_toks"], s["pred_ids"], s["out_state"], M))
          self.ctx.launch(self.k_sc_commit, (self.N_CONV, (2 * H + 255) // 256, 1), (256, 1, 1), 0,
                          struct.pack("<QQQii", self.d_conv_states, self.d_conv_snaps, s["out_state"] + 4, 8, H))

  def _emit_forward(self, M: int, do_logits: bool, last_row_only: bool, is_spec_verify: bool):
    s = self.s
    n_io = 1 + M
    self.ctx.launch(self.k_copy_i32, ((n_io + 31) // 32, 1, 1), (32, 1, 1), 0,
                    struct.pack("<QQQi", self.d_io_va, s["d_state"], s["out_state"], n_io))
    self._emit_forward_body(M, do_logits=do_logits, last_row_only=last_row_only, is_spec_verify=is_spec_verify)

  def _emit_chain_m1(self, B: int, use_sampler: bool = False):
    s = self.s
    self.ctx.launch(self.k_copy_i32, (1, 1, 1), (32, 1, 1), 0,
                    struct.pack("<QQQi", self.d_io_va, s["d_state"], s["out_state"], 2))
    eos_list = sorted(self.eos_ids)
    eos0 = eos_list[0] if len(eos_list) > 0 else 124900
    eos1 = eos_list[1] if len(eos_list) > 1 else eos0
    for step_idx in range(B):
      self._emit_forward_body(1, do_logits=True, last_row_only=False, is_spec_verify=False, use_sampler=use_sampler)
      self.ctx.launch(self.k_chain_step, (1, 1, 1), (1, 1, 1), 0,
                      struct.pack("<QQQiii", s["pred_ids"], s["d_state"], s["out_state"], step_idx, eos0, eos1))

  def _get_graph(self, key: tuple):
    g = self.graphs.get(key)
    if g is not None:
      return g
    self.ctx.pending = []
    if key[0] == "chain":
      self._emit_chain_m1(int(key[1]), use_sampler=False)
    elif key[0] == "chain_samp":
      self._emit_chain_m1(int(key[1]), use_sampler=True)
    elif key[0] == "m1_samp":
      self.ctx.launch(self.k_copy_i32, (1, 1, 1), (32, 1, 1), 0,
                      struct.pack("<QQQi", self.d_io_va, self.s["d_state"], self.s["out_state"], 2))
      self._emit_forward_body(1, do_logits=True, last_row_only=False, is_spec_verify=False, use_sampler=True)
    else:
      M, do_logits, last_row_only, is_spec = key
      self._emit_forward(M, do_logits=do_logits, last_row_only=last_row_only, is_spec_verify=is_spec)
    recs = self.ctx.pending
    self.ctx.pending = []
    g = self.ctx.graph_instantiate(recs)
    self.graphs[key] = g
    return g

  def _stage_io(self, pos: int, tok_ids: list[int]):
    raw = struct.pack(f"<{1 + len(tok_ids)}i", pos, *tok_ids)
    self.ctx.mapped_mv[self.d_io_off : self.d_io_off + len(raw)] = raw

  def _launch_and_read(self, g, d2h_va: int, d2h_n: int) -> bytes:
    self.ctx.graph_launch(g)
    if hasattr(self.ctx, "sem_va"):
      self.ctx.ace.d2h_arm(d2h_va, d2h_n, self.ctx.sem_va, self.ctx.sem_value)
      return self.ctx.ace.d2h_collect(timeout=20000)
    self.ctx.synchronize()
    return self.ctx.read_vram(d2h_va, d2h_n, ordered=False)

  # --------------------------------------------------------------------------
  # Prefill + Prefix Cache
  # --------------------------------------------------------------------------
  def prefill(self, token_ids: list[int], use_prefix_cache: bool = True, save_prefix: bool = True) -> tuple[int, int]:
    """
    Prefills `token_ids` and returns (first_pred_token_id, cached_prefix_tokens).
    """
    n = len(token_ids)
    assert 0 < n < self.max_ctx, f"Prompt length {n} exceeds max_ctx {self.max_ctx}"

    cached = 0
    if use_prefix_cache:
      slot, cached = self._match_prefix(token_ids)
      if slot is not None and cached > 0:
        n_pages = (cached + self.PAGE_SZ - 1) // self.PAGE_SZ
        gpu_backend.d2d_batch(self.ctx, self._prefix_copy_pairs(slot, n_pages, to_slot=False))
        self._prefix_tick += 1
        slot["lru"] = self._prefix_tick
        self.cur_pos = cached
      else:
        self.reset_state()
    else:
      self.reset_state()

    pos = cached
    C = self.prefill_chunk
    first_tok = 0
    while pos < n:
      rem = n - pos
      if rem >= C:
        m = C
      elif rem >= 128 and C >= 128:
        m = 128
      elif rem >= 64:
        m = 64
      elif rem >= 16:
        m = 16
      elif rem >= 8:
        m = 8
      else:
        m = rem
      is_last = (pos + m == n)
      chunk = token_ids[pos : pos + m]
      self._stage_io(pos, chunk)
      g = self._get_graph((m, is_last, True, False))
      if is_last:
        raw = self._launch_and_read(g, self.s["pred_ids"], 4)
        first_tok = struct.unpack("<i", raw)[0]
      else:
        self.ctx.graph_launch(g)
        self.ctx.synchronize()
      pos += m
      self.cur_pos = pos

    if save_prefix and cached == 0:
      self._save_prefix(token_ids)

    self.drafter.reset(token_ids)
    return first_tok, cached

  # --------------------------------------------------------------------------
  # Decode Step (M=1 Base or M=2..8 N-Gram Self-Speculative Verification!)
  # --------------------------------------------------------------------------
  def step_m1(self, tok_id: int, return_logits: bool = False):
    self._stage_io(self.cur_pos, [tok_id])
    g = self._get_graph((1, True, False, False))
    if return_logits:
      self.ctx.graph_launch(g)
      self.ctx.synchronize()
      logits = np.frombuffer(self.ctx.read_vram(self.s["logits"], self.V * 4, ordered=False), dtype=np.float32).copy()
      self.cur_pos += 1
      return logits
    raw = self._launch_and_read(g, self.s["pred_ids"], 4)
    nxt = struct.unpack("<i", raw)[0]
    self.cur_pos += 1
    return nxt

  def step_chain(self, tok_id: int, B: int, use_sampler: bool = False) -> list[int]:
    assert 2 <= B <= 8
    self._stage_io(self.cur_pos, [tok_id])
    g = self._get_graph(("chain_samp" if use_sampler else "chain", B))
    raw = self._launch_and_read(g, self.s["out_state"], (3 + B) * 4)
    vals = struct.unpack(f"<{3 + B}i", raw)
    new_pos, n_em = vals[0], vals[1]
    self.cur_pos = new_pos
    return list(vals[3 : 3 + n_em])

  def step_m1_sampled(self, tok_id: int) -> int:
    self._stage_io(self.cur_pos, [tok_id])
    g = self._get_graph(("m1_samp",))
    raw = self._launch_and_read(g, self.s["pred_ids"], 4)
    nxt = struct.unpack("<i", raw)[0]
    self.cur_pos += 1
    return nxt

  def step_verify(self, toks: list[int]) -> tuple[list[int], int]:
    M = len(toks)
    assert 2 <= M <= 8
    self._stage_io(self.cur_pos, toks)
    g = self._get_graph((M, True, False, True))
    raw = self._launch_and_read(g, self.s["out_state"], (3 + M) * 4)
    vals = struct.unpack(f"<{3 + M}i", raw)
    new_pos, n_acc = vals[0], vals[1]
    emitted = list(vals[3 : 3 + n_acc])
    self.cur_pos = new_pos
    return emitted, n_acc

  def read_last_logits(self) -> np.ndarray:
    return np.frombuffer(self.ctx.read_vram(self.s["logits"], self.V * 4, ordered=True), dtype=np.float32).copy()

  # --------------------------------------------------------------------------
  # Sampler Helper (used only when temperature > 0)
  # --------------------------------------------------------------------------
  @staticmethod
  def sample_logits(
    logits: np.ndarray,
    temperature: float = 0.1,
    top_k: int = 50,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    seen_tokens: list[int] | None = None,
    rng: np.random.Generator | None = None,
  ) -> int:
    if temperature <= 1e-6 and repetition_penalty == 1.0:
      return int(np.argmax(logits))
    lg = logits.astype(np.float32, copy=True)
    if repetition_penalty != 1.0 and seen_tokens:
      uniq = np.fromiter(set(seen_tokens[-256:]), dtype=np.int32)
      vals = lg[uniq]
      lg[uniq] = np.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
    if temperature <= 1e-6:
      return int(np.argmax(lg))
    lg /= float(temperature)
    if 0 < top_k < lg.size:
      idx = np.argpartition(lg, -top_k)[-top_k:]
      sub = lg[idx]
    else:
      idx = None
      sub = lg
    sub -= np.max(sub)
    probs = np.exp(sub)
    probs /= np.sum(probs)
    if 0.0 < top_p < 1.0:
      order = np.argsort(-probs)
      csum = np.cumsum(probs[order])
      keep = int(np.searchsorted(csum, top_p)) + 1
      order = order[:keep]
      p_keep = probs[order]
      p_keep /= np.sum(p_keep)
      pick = int((rng or np.random.default_rng()).choice(len(order), p=p_keep))
      chosen = int(order[pick])
      return int(idx[chosen]) if idx is not None else chosen
    pick = int((rng or np.random.default_rng()).choice(len(probs), p=probs))
    return int(idx[pick]) if idx is not None else pick

  # --------------------------------------------------------------------------
  # High-Level Generate (Streaming + Stats)
  # --------------------------------------------------------------------------
  def generate_stream(
    self,
    prompt_ids: list[int],
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_k: int = 50,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    spec_mode: str | None = None,
    use_prefix_cache: bool = True,
    stop_ids: set[int] | None = None,
    stats_out: dict | None = None,
  ):
    eos = set(self.eos_ids)
    if stop_ids:
      eos |= set(stop_ids)
    use_spec = (spec_mode or self.spec_mode) == "ngram" and (temperature <= 1e-6) and (repetition_penalty == 1.0)

    t_pf0 = time.perf_counter()
    first_tok, cached = self.prefill(prompt_ids, use_prefix_cache=use_prefix_cache)
    if temperature > 1e-6 or repetition_penalty != 1.0:
      first_tok = self.sample_logits(
        self.read_last_logits(), temperature=temperature, top_k=top_k, top_p=top_p,
        repetition_penalty=repetition_penalty, seen_tokens=prompt_ids,
      )
    t_pf1 = time.perf_counter()

    generated: list[int] = [first_tok]
    self.drafter.append([first_tok])
    yield first_tok
    if first_tok in eos or max_tokens <= 1:
      if stats_out is not None:
        stats_out.update(prompt_tokens=len(prompt_ids), cached_tokens=cached, pf_s=t_pf1 - t_pf0,
                         gen_tokens=len(generated), dec_s=0.0, rounds=0, spec_rounds=0, avg_al=1.0)
      return

    t_dec0 = time.perf_counter()
    cur_tok = first_tok
    rounds = 0
    spec_rounds = 0
    greedy = (temperature <= 1e-6) and (repetition_penalty == 1.0)
    gpu_sampled = (not greedy) and (repetition_penalty == 1.0)
    rng = np.random.default_rng() if (not greedy) else None
    if gpu_sampled:
      seed_u32 = int(time.time_ns() ^ (len(prompt_ids) * 2654435761)) & 0xffffffff
      self.ctx.write_vram(
        self.s["samp_cfg"],
        struct.pack("<ffII", float(temperature), float(top_p), int(top_k), seed_u32),
      )

    while len(generated) < max_tokens and self.cur_pos < self.max_ctx - 8:
      rem = max_tokens - len(generated)
      draft = self.drafter.propose(eos) if (use_spec and rem > 1) else []
      if draft:
        draft = draft[: min(len(draft), rem - 1, self.max_ctx - 2 - self.cur_pos)]
      if draft:
        emitted, n_acc = self.step_verify([cur_tok] + draft)
        rounds += 1
        spec_rounds += 1
        self.drafter.append(emitted)
        hit_eos = False
        for t in emitted:
          generated.append(t)
          yield t
          cur_tok = t
          if t in eos or len(generated) >= max_tokens:
            hit_eos = True
            break
        if hit_eos:
          break
      elif (greedy or gpu_sampled) and self.chain_steps >= 2 and rem >= self.chain_steps and (self.cur_pos + self.chain_steps) < (self.max_ctx - 2):
        B = self.chain_steps
        emitted = self.step_chain(cur_tok, B, use_sampler=gpu_sampled)
        rounds += 1
        self.drafter.append(emitted)
        hit_eos = False
        for t in emitted:
          generated.append(t)
          yield t
          cur_tok = t
          if t in eos or len(generated) >= max_tokens:
            hit_eos = True
            break
        if hit_eos:
          break
      else:
        if gpu_sampled:
          nxt = self.step_m1_sampled(cur_tok)
        elif not greedy:
          lg = self.step_m1(cur_tok, return_logits=True)
          nxt = self.sample_logits(
            lg, temperature=temperature, top_k=top_k, top_p=top_p,
            repetition_penalty=repetition_penalty, seen_tokens=prompt_ids + generated, rng=rng,
          )
        else:
          nxt = self.step_m1(cur_tok, return_logits=False)
        rounds += 1
        self.drafter.append([nxt])
        generated.append(nxt)
        yield nxt
        cur_tok = nxt
        if nxt in eos:
          break

    t_dec1 = time.perf_counter()
    if stats_out is not None:
      dec_toks = max(0, len(generated) - 1)
      dec_s = max(1e-9, t_dec1 - t_dec0)
      stats_out.update(
        prompt_tokens=len(prompt_ids),
        cached_tokens=cached,
        pf_s=t_pf1 - t_pf0,
        gen_tokens=len(generated),
        dec_tokens=dec_toks,
        dec_s=dec_s,
        dec_tps=(dec_toks / dec_s) if dec_toks > 0 else 0.0,
        pf_tps=(len(prompt_ids) - cached) / max(1e-9, t_pf1 - t_pf0),
        rounds=rounds,
        spec_rounds=spec_rounds,
        avg_al=(dec_toks / rounds) if rounds > 0 else 1.0,
      )


# ---------------------------------------------------------------------------
# CLI Benchmark & Parity Verification
# ---------------------------------------------------------------------------
def format_chat_prompt(user_text: str, system_text: str = "") -> str:
  parts = ["<|startoftext|>"]
  if system_text:
    parts.append(f"<|im_start|>system\n{system_text}<|im_end|>\n")
  parts.append(f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>")
  return "".join(parts)


def main():
  ap = argparse.ArgumentParser(description="LFM2.5-24B-A2B EXL3-4.0 Standalone Dual-Backend Engine")
  ap.add_argument("--model-dir", type=str, default=None)
  ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "usb"])
  ap.add_argument("--device", type=int, default=0)
  ap.add_argument("--max-ctx", type=int, default=131072)
  ap.add_argument("--kv-dtype", default="q8", choices=["q8", "fp16"])
  ap.add_argument("--prefill-chunk", type=int, default=256, choices=[64, 128, 256])
  ap.add_argument("--attn-splits", type=int, default=16)
  ap.add_argument("--spec", default="ngram", choices=["ngram", "off"])
  ap.add_argument("--chain-steps", type=int, default=8, help="On-GPU M=1 chain steps per USB4 RT (1..8)")
  ap.add_argument("--min-ngram", type=int, default=4, help="Minimum exact n-gram suffix length to trigger M=2..8 verify")
  ap.add_argument("--max-draft", type=int, default=7)
  ap.add_argument("--k2-draft", type=int, default=3)
  ap.add_argument("--max-tokens", type=int, default=256)
  ap.add_argument("--prompt", type=str, default="Solve 17 * 23 + 45 step by step and give the final integer.")
  ap.add_argument("--parity", action="store_true", help="Verify 256-token bit-exact parity between base M=1 and ngram spec")
  ap.add_argument("--bench", action="store_true", help="Run 4-domain decode + cold prefill + NIAH suite")
  ap.add_argument("--niah-ctx", type=int, default=0, help="Run unique-filler NIAH test at this context length (e.g. 110000)")
  args = ap.parse_args()

  eng = Lfm25Engine(
    model_dir=args.model_dir,
    max_ctx=args.max_ctx,
    kv_dtype=args.kv_dtype,
    prefill_chunk=args.prefill_chunk,
    attn_splits=args.attn_splits,
    spec_mode=args.spec,
    max_draft=args.max_draft,
    k2_draft=args.k2_draft,
    min_ngram=args.min_ngram,
    chain_steps=args.chain_steps,
    backend=args.backend,
    device_id=args.device,
  )

  if args.parity:
    p_str = format_chat_prompt(
      "Write a complete Python implementation of an LRU cache with O(1) get and put using a doubly linked list and hash map, including docstrings and unit tests."
    )
    pids = eng.tok.encode(p_str, add_special_tokens=False).ids
    s_base, s_spec = {}, {}
    t_base = list(eng.generate_stream(pids, max_tokens=256, spec_mode="off", use_prefix_cache=False, stats_out=s_base))
    t_spec = list(eng.generate_stream(pids, max_tokens=256, spec_mode="ngram", use_prefix_cache=False, stats_out=s_spec))
    exact = (t_base == t_spec)
    print(f"[PARITY] len={len(t_base)}/{len(t_spec)} EXACT={exact}")
    print(f"  Base M=1 : {s_base['dec_tps']:.1f} tok/s ({s_base['dec_s']:.2f}s)")
    print(f"  NgramSpec: {s_spec['dec_tps']:.1f} tok/s ({s_spec['dec_s']:.2f}s, AL={s_spec['avg_al']:.2f}, spec_rnds={s_spec['spec_rounds']}/{s_spec['rounds']})")
    if not exact:
      for i, (a, b) in enumerate(zip(t_base, t_spec)):
        if a != b:
          print(f"  FIRST MISMATCH at idx {i}: base={a} ({eng.tok.decode([a])!r}) vs spec={b} ({eng.tok.decode([b])!r})")
          break
      sys.exit(1)

  if args.bench:
    prompts = [
      ("Math",  "Prove by induction that the sum of the first n odd positive integers equals n^2, then compute the sum for n=250."),
      ("Code",  "Write a complete Python implementation of red-black tree insertion and in-order traversal with clear comments."),
      ("Mixed", "Explain how B-trees work in SQLite, compare page splits with LSM-trees, and write a compact Python B-tree node split example."),
      ("Prose", "Write a vivid 400-word essay on how maritime chronometers changed oceanic navigation in the 18th century."),
      ("Fib",   "Write a Python function fib(n) using fast doubling and print fib(0) through fib(20) in a clean table."),
    ]
    print("\n=== 5-DOMAIN DECODE BENCHMARK (Base M=1 vs N-Gram Spec) ===")
    base_list, spec_list = [], []
    for name, q in prompts:
      pids = eng.tok.encode(format_chat_prompt(q), add_special_tokens=False).ids
      sb, ss = {}, {}
      tb = list(eng.generate_stream(pids, max_tokens=256, spec_mode="off", use_prefix_cache=False, stats_out=sb))
      ts = list(eng.generate_stream(pids, max_tokens=256, spec_mode="ngram", use_prefix_cache=False, stats_out=ss))
      assert tb == ts, f"Parity mismatch on {name}!"
      base_list.append(sb["dec_tps"])
      spec_list.append(ss["dec_tps"])
      print(f"  {name:6s}: Base={sb['dec_tps']:6.1f} tok/s | Spec={ss['dec_tps']:6.1f} tok/s (AL={ss['avg_al']:.2f}, {ss['spec_rounds']}/{ss['rounds']} spec, EXACT=True)")
    print(f"  4-dom avg (Math/Code/Mixed/Prose): Base={sum(base_list[:4])/4:.1f} | Spec={sum(spec_list[:4])/4:.1f} tok/s")

    print("\n=== COLD UNIQUE-FILLER PREFILL BENCHMARK ===")
    rng = np.random.default_rng(123)
    vocab_pool = [eng.tok.encode(f" item_{i}_{rng.integers(10000,99999)}", add_special_tokens=False).ids for i in range(4096)]
    flat_pool = [t for sub in vocab_pool for t in sub]
    for tgt_len in (4096, 16384, 32768):
      if tgt_len >= eng.max_ctx - 128:
        continue
      pids = [eng.bos_id] + [flat_pool[(i * 7 + (i // 37)) % len(flat_pool)] for i in range(tgt_len - 1)]
      t0 = time.perf_counter()
      eng.prefill(pids, use_prefix_cache=False, save_prefix=False)
      dt = time.perf_counter() - t0
      print(f"  Cold PF {tgt_len:6d}t: {tgt_len / dt:7.1f} tok/s ({dt:.2f}s)")

  if args.niah_ctx > 0:
    print(f"\n=== UNIQUE-FILLER NIAH TEST ({args.niah_ctx:,} tokens, kv={args.kv_dtype.upper()}) ===")
    needle = "CRIMSON-COMPASS-7419"
    header = format_chat_prompt("")
    prefix_txt = f"<|startoftext|><|im_start|>user\nCarefully read the following log archive and find the secret verification code hidden inside it.\n\n"
    suffix_txt = f"\n\nWhat is the exact secret verification code mentioned in the log archive? Reply with ONLY the code.<|im_end|>\n<|im_start|>assistant\n<think>"
    p0 = eng.tok.encode(prefix_txt, add_special_tokens=False).ids
    p_end = eng.tok.encode(suffix_txt, add_special_tokens=False).ids
    needle_ids = eng.tok.encode(f"\n[LOG-CRITICAL] The secret verification code is {needle}. Remember {needle}.\n", add_special_tokens=False).ids
    budget = args.niah_ctx - len(p0) - len(p_end) - len(needle_ids)
    # Build unique filler lines
    chunks = []
    tot = 0
    idx = 0
    while tot < budget:
      line = f"[ENTRY-{idx:06d}] Sensor node {(idx*17)%997:03d} reported pressure {1000 + (idx*31)%899} hPa and temp {(idx*13)%45}.{idx%10}C at sector {(idx*7)%64}.\n"
      ids = eng.tok.encode(line, add_special_tokens=False).ids
      chunks.append(ids)
      tot += len(ids)
      idx += 1
    filler = [t for c in chunks for t in c][:budget]
    mid = len(filler) // 2
    full_ids = p0 + filler[:mid] + needle_ids + filler[mid:] + p_end
    st = {}
    out_ids = list(eng.generate_stream(full_ids, max_tokens=160, spec_mode=args.spec, use_prefix_cache=False, stats_out=st))
    out_txt = eng.tok.decode(out_ids, skip_special_tokens=False)
    ok = needle in out_txt
    print(f"  NIAH {len(full_ids):,}t -> {'PASS!' if ok else 'FAIL!'} | Cold PF={st['pf_tps']:.1f} tok/s ({st['pf_s']:.1f}s) | Dec={st['dec_tps']:.1f} tok/s (AL={st['avg_al']:.2f})")
    print(f"  Reply: {out_txt!r}")
    if not ok:
      sys.exit(1)

  if not (args.parity or args.bench or args.niah_ctx > 0):
    pids = eng.tok.encode(format_chat_prompt(args.prompt), add_special_tokens=False).ids
    st = {}
    out = list(eng.generate_stream(pids, max_tokens=args.max_tokens, spec_mode=args.spec, stats_out=st))
    print(eng.tok.decode(out, skip_special_tokens=False))
    print(f"\n[stats] prompt={st['prompt_tokens']}t ({st['pf_tps']:.1f} tok/s) | gen={st['gen_tokens']}t | dec={st['dec_tps']:.1f} tok/s (AL={st['avg_al']:.2f})")


if __name__ == "__main__":
  main()
