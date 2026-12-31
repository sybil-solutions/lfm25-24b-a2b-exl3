# lfm25-24b-a2b-exl3

Standalone, zero-PyTorch dual-backend EXL3 inference engine and OpenAI-compatible API server for **`LiquidAI/LFM2.5-24B-A2B`** (`0xBakeer/TandemLLM-LFM2.5-24B-A2B-EXL3-4.0`, 4.0 bpw `mul1` with 6-bit `lm_head` and 100% GPU-resident BF16 embeddings) engineered for a single **16 GB Blackwell GPU** (e.g. **NVIDIA GeForce RTX 5060 Ti 16 GB**).

Runs out of the box on BOTH:
- **Native Linux / Windows-WSL2 PCIe NVIDIA GPUs** via direct `libcuda.so.1` / `nvcuda.dll` (`--backend cuda`, zero PyTorch / zero tinygrad!)
- **Apple Silicon macOS + RTX 5060 Ti 16 GB over Chestnut ASM2464 USB4** (`--backend usb`, zero macOS NVIDIA drivers!)

## Architecture & VRAM Layout (13.48 GiB / 15.55 GiB — 2.07 GiB Free)

`LiquidAI/LFM2.5-24B-A2B` is a 40-layer hybrid ShortConv + Full-Attention sparse MoE (`24B` total / `~2B` active):
- **30 ShortConv layers** (`conv_L_cache = 3`, `in_proj 2048→6144` 4b, depthwise causal conv, `out_proj 2048→2048` 4b — total recurrent state across all 30 layers is only `0.48 MiB`!)
- **10 Full-Attention layers** (`L2, 6, 10, 14, 18, 22, 26, 30, 34, 38`, `NQ=32, NKV=8, HD=64` GQA-4, QK-RMSNorm, RoPE `θ=10,000,000`)
- **2 Dense SwiGLU layers** (`L0, L1`, `I=11776`, 4b) + **38 Sparse MoE layers** (`L2..L39`, `64` experts, `top-4`, `I=1536`, sigmoid + `expert_bias` routing, 4b)
- **All 128,000 BF16 embeddings (`0.49 GiB`) + 6-bit `lm_head` (`0.18 GiB`) 100% GPU-resident** (`11.77 GiB` total weights)
- **Full native 131,072-token (128K) Paged KV cache**: `1.29 GiB` in near-lossless `Q8_0` (default) or `2.50 GiB` in lossless `FP16` (`--kv-dtype fp16`)
- **2× 16K GPU Prefix Cache slots** (`330.9 MiB`, pure D2D VRAM snapshots) + `100.6 MiB` `M=256` scratch

## Honest Speed Climb (RTX 5060 Ti 16 GB USB4, Mac mini M4)

Every kernel compiles with **0 bytes stack frame, 0 bytes spill** on `sm_120` (`nvcc 13.0.88`) and passes **8/8 native Linux `libcuda.so.1` numerical smoke tests** (`tests/smoke_cuda.py`) against FP64 NumPy references.

| Wave | Optimization | Base `M=1` | `Chain-8` (5/5 EXACT) | `Chain-8 + NG4` | Cold Prefill (4K / 16K / 32K / 120K) |
|---|---|---:|---:|---:|---|
| Wave 0 | Baseline (`ks=1`, un-shared Q-head prefill) | 136.0 tok/s | — | — | 2,808 / 2,033 / 1,485 / — |
| Wave 1 | MoE Split-K (`ks=2`) | 152.0 tok/s | — | — | — |
| Wave 2 | `ks_gu=4, ks_dn=2` + On-GPU `Chain-8` + GQA-4 Reg-Q/S/P FlashAttn | 149.4 tok/s | 176.9 tok/s | — | **3,057 / 2,978 / 2,740 / 1,976** (115K) |
| Wave 3 | Fused 64-CTA Add+RMSNorm+Router+Top4 + `ks=8` out_proj + `ks=3` down | 160.2 tok/s | 191.7 tok/s | 197.3 tok/s | 3,057 / 2,978 / 2,740 / 1,976 |
| **Wave 4** | **Fused SwiGLU-MoE-Down (-38 barriers) + Fused QKV/W1W3 (-22 barriers) + `attn_splits=16`** | **163.2 tok/s** | **196.5 tok/s** (`197.9` peak) | **200.3 tok/s** (`212.7` peak) | **3,057 / 2,978 / 2,740 / 1,951** (120K PASS) |

### Domain Breakdown (Wave 4, 256 tokens, 128K `Q8` KV)
- **Prose**: **212.7 tok/s** (`Chain-8 + NG4`) · **197.9 tok/s** (`Chain-8` EXACT)
- **Fibonacci / Code Table**: **205.2 tok/s** (`Chain-8 + NG4`) · **197.5 tok/s** (`Chain-8` EXACT)
- **Mixed Technical**: **200.1 tok/s** (`Chain-8 + NG4`) · **197.4 tok/s** (`Chain-8` EXACT)
- **Reasoning Math**: **197.3 tok/s** (`Chain-8 + NG4`) · **193.0 tok/s** (`Chain-8` EXACT)
- **Python Code**: **197.9 tok/s** (`Chain-8` EXACT) · **191.3 tok/s** (`Chain-8 + NG4`)
- **1,024-token Sustained**: **198.1 tok/s** (`Chain-8 + NG4`, `5.17 s`) · **197.5 tok/s** (`Chain-8` EXACT)
- **120,000-token Unique-Filler Q8 NIAH**: **PASS** (`CRIMSON-COMPASS-7419` verbatim, **1,950.6 tok/s** cold prefill in `61.5 s`, **91.7 tok/s** decode at 120K!)

## Quick Start

### 1. Install dependencies & download weights
```bash
./scripts/setup.sh
huggingface-cli download 0xBakeer/TandemLLM-LFM2.5-24B-A2B-EXL3-4.0 \
  --local-dir ~/models/lfm25-24b-a2b-exl3-4.0bpw
```

### 2. Run native Linux/WSL2 smoke tests (zero PyTorch)
```bash
.venv/bin/python tests/smoke_cuda.py --backend cuda --device 0
```

### 3. Serve OpenAI-compatible API
```bash
# Native Linux / Windows-WSL2 PCIe GPU:
.venv/bin/python serve.py \
  --backend cuda --device 0 \
  --model-dir ~/models/lfm25-24b-a2b-exl3-4.0bpw \
  --max-ctx 131072 --kv-dtype q8 --prefill-chunk 256 \
  --chain-steps 8 --spec ngram --min-ngram 4 \
  --host 0.0.0.0 --port 8080

# Apple Silicon macOS + RTX 5060 Ti USB4:
.venv/bin/python serve.py \
  --backend usb \
  --model-dir ~/models/lfm25-24b-a2b-exl3-4.0bpw \
  --max-ctx 131072 --kv-dtype q8 --prefill-chunk 256 \
  --chain-steps 8 --spec ngram --min-ngram 4 \
  --host 127.0.0.1 --port 8080
```

### 4. Recompile kernels for other NVIDIA architectures (optional)
Precompiled zero-spill `sm_120` cubins ship in `cubins/`. For other GPUs (`sm_86`, `sm_89`, `sm_90`, `sm_100`, `sm_121`), `gpu_backend.py` compiles automatically via `nvcc` or run:
```bash
./scripts/build_kernels.sh sm_121
```
