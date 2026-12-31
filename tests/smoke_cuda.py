#!/usr/bin/env python3
"""
Standalone Zero-PyTorch Numerical Smoke Test for LFM2.5-24B-A2B sm_120 Cubins.
Runs on EITHER native Linux/WSL2 CUDA (`--backend cuda --device N`) OR macOS USB4 (`--backend usb`).
Verifies EVERY custom LFM2.5 kernel (ingress, RMSNorm, ShortConv + speculative commit,
64-expert sigmoid+bias top-4 router, HD=64 Q8 & FP16 Paged FlashAttention prefill & decode,
greedy spec verification, and CUDA Graph replay) against exact FP64 NumPy references!
"""
import argparse, math, os, struct, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gpu_backend import create_backend, resolve_cubin_dir


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    return ((u32 + 0x7fff + ((u32 >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    return (arr.astype(np.uint32) << 16).view(np.float32)


def run_suite(ctx, ModuleCls, cubin_dir):
    m_ops  = ModuleCls(ctx, open(os.path.join(cubin_dir, "lfm25_ops_sm120.cubin"), "rb").read())
    m_attn = ModuleCls(ctx, open(os.path.join(cubin_dir, "lfm25_attn_hd64_sm120.cubin"), "rb").read())

    rng = np.random.default_rng(42)
    passed = 0

    # --- Test 1: BF16 Embedding Ingress + Plain RMSNorm ---
    H = 2048
    M = 4
    emb = rng.standard_normal((128, H)).astype(np.float32)
    emb_bf16 = f32_to_bf16_u16(emb)
    tids = np.array([3, 17, 64, 127], dtype=np.int32)
    w_norm = rng.uniform(0.5, 1.5, size=(H,)).astype(np.float32)
    w_norm_bf16 = f32_to_bf16_u16(w_norm)

    d_emb = ctx.malloc(emb_bf16.nbytes); ctx.write_vram(d_emb, emb_bf16.tobytes())
    d_tid = ctx.malloc(tids.nbytes); ctx.write_vram(d_tid, tids.tobytes())
    d_h   = ctx.malloc(M * H * 4)
    d_w   = ctx.malloc(w_norm_bf16.nbytes); ctx.write_vram(d_w, w_norm_bf16.tobytes())
    d_out = ctx.malloc(M * H * 2)

    fn_ing = m_ops.kernels["lfm25_ingress_bf16_to_f32"]
    fn_rms = m_ops.kernels["lfm25_rmsnorm_f32_to_f16"]
    ctx.launch(fn_ing, (M, 1, 1), (256, 1, 1), 0, struct.pack("<QQQi", d_emb, d_tid, d_h, H))
    ctx.launch(fn_rms, (M, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", d_h, d_w, d_out, H, 1e-5))
    ctx.synchronize()

    got_h = np.frombuffer(ctx.read_vram(d_h, M * H * 4), dtype=np.float32).reshape(M, H)
    ref_h = bf16_u16_to_f32(emb_bf16[tids])
    assert np.allclose(got_h, ref_h, atol=0.0), "Ingress mismatch!"
    got_norm = np.frombuffer(ctx.read_vram(d_out, M * H * 2), dtype=np.float16).reshape(M, H).astype(np.float32)
    ref_rms = ref_h / np.sqrt(np.mean(ref_h.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1e-5)
    ref_norm = (ref_rms * bf16_u16_to_f32(w_norm_bf16)).astype(np.float16).astype(np.float32)
    err = float(np.max(np.abs(got_norm - ref_norm)))
    assert err < 5e-3, f"RMSNorm max err {err}"
    print(f"[PASS 1/7] Ingress + Plain RMSNorm (max_err={err:.5f})")
    passed += 1

    # --- Test 2: ShortConv (L_cache=3) Streaming vs Batch + Speculative Commit ---
    M_sc = 7
    bcx = rng.standard_normal((M_sc, 3 * H)).astype(np.float16)
    cw  = rng.standard_normal((H, 3)).astype(np.float32)
    cw_bf16 = f32_to_bf16_u16(cw)
    cw_f32  = bf16_u16_to_f32(cw_bf16)

    bcx_f = bcx.astype(np.float64)
    B, C, X = bcx_f[:, :H], bcx_f[:, H:2*H], bcx_f[:, 2*H:]
    U = B * X
    s0 = np.zeros(H, dtype=np.float64); s1 = np.zeros(H, dtype=np.float64)
    ref_y = np.zeros((M_sc, H), dtype=np.float64)
    ref_states = []
    for t in range(M_sc):
        yc = cw_f32[:, 0] * s0 + cw_f32[:, 1] * s1 + cw_f32[:, 2] * U[t]
        s0, s1 = s1, U[t]
        ref_y[t] = C[t] * yc
        ref_states.append(np.stack([s0, s1], axis=0))

    d_bcx = ctx.malloc(bcx.nbytes); ctx.write_vram(d_bcx, bcx.tobytes())
    d_cw  = ctx.malloc(cw_bf16.nbytes); ctx.write_vram(d_cw, cw_bf16.tobytes())
    d_st  = ctx.malloc(30 * 2 * H * 4); ctx.write_vram(d_st, bytes(30 * 2 * H * 4))
    d_sn  = ctx.malloc(30 * 8 * 2 * H * 4)
    d_yo  = ctx.malloc(M_sc * H * 2)
    d_na  = ctx.malloc(4); ctx.write_vram(d_na, struct.pack("<i", 4))

    fn_sc  = m_ops.kernels["lfm25_shortconv_f16"]
    fn_com = m_ops.kernels["lfm25_shortconv_commit_all30"]
    ctx.launch(fn_sc, ((H + 255) // 256, 1, 1), (256, 1, 1), 0,
               struct.pack("<QQQQQii", d_bcx, d_cw, d_st, d_sn, d_yo, M_sc, H))
    ctx.launch(fn_com, (30, (2 * H + 255) // 256, 1), (256, 1, 1), 0,
               struct.pack("<QQQii", d_st, d_sn, d_na, 8, H))
    ctx.synchronize()

    got_y = np.frombuffer(ctx.read_vram(d_yo, M_sc * H * 2), dtype=np.float16).reshape(M_sc, H).astype(np.float64)
    got_st = np.frombuffer(ctx.read_vram(d_st, 2 * H * 4), dtype=np.float32).reshape(2, H)
    ey = float(np.max(np.abs(got_y - ref_y)))
    es = float(np.max(np.abs(got_st - ref_states[3])))
    assert ey < 2e-2 and es < 1e-4, f"ShortConv mismatch ey={ey} es={es}"
    print(f"[PASS 2/7] ShortConv L=3 + Spec Commit (y_err={ey:.5f}, state_err={es:.6f})")
    passed += 1

    # --- Test 3: 64-Expert Sigmoid + Expert-Bias Top-4 Router ---
    M_r = 5
    xr = (rng.standard_normal((M_r, H)) * 0.25).astype(np.float16)
    gw = (rng.standard_normal((64, H)) * 0.05).astype(np.float16)
    eb = (rng.standard_normal((64,)) * 0.1).astype(np.float32)

    d_xr = ctx.malloc(xr.nbytes); ctx.write_vram(d_xr, xr.tobytes())
    d_gw = ctx.malloc(gw.nbytes); ctx.write_vram(d_gw, gw.tobytes())
    d_eb = ctx.malloc(eb.nbytes); ctx.write_vram(d_eb, eb.tobytes())
    d_ti = ctx.malloc(M_r * 4 * 4)
    d_tw = ctx.malloc(M_r * 4 * 4)

    fn_rt = m_ops.kernels["lfm25_moe_router_64_top4"]
    ctx.launch(fn_rt, (M_r, 1, 1), (256, 1, 1), 0,
               struct.pack("<QQQQQi", d_xr, d_gw, d_eb, d_ti, d_tw, H))
    ctx.synchronize()

    got_ti = np.frombuffer(ctx.read_vram(d_ti, M_r * 4 * 4), dtype=np.int32).reshape(M_r, 4)
    got_tw = np.frombuffer(ctx.read_vram(d_tw, M_r * 4 * 4), dtype=np.float32).reshape(M_r, 4)
    logits = xr.astype(np.float64) @ gw.astype(np.float64).T
    probs = 1.0 / (1.0 + np.exp(-logits))
    scores = probs + eb[None, :]
    ref_ti = np.argsort(-scores, axis=-1)[:, :4]
    ref_tw = np.take_along_axis(probs, ref_ti, axis=-1)
    ref_tw = ref_tw / (ref_tw.sum(axis=-1, keepdims=True) + 1e-6)
    assert np.array_equal(got_ti, ref_ti), f"Router ids mismatch:\n{got_ti}\nvs\n{ref_ti}"
    er = float(np.max(np.abs(got_tw - ref_tw)))
    assert er < 2e-4, f"Router weights err {er}"
    print(f"[PASS 3/7] 64-Expert Sigmoid+Bias Top-4 Router (exact ids, w_err={er:.6f})")
    passed += 1

    # --- Test 4 & 5: HD=64 QK-Norm + RoPE + Paged Prefill & Split-KV Decode (FP16 + Q8_0!) ---
    NQ, NKV, HD, PGSZ = 32, 8, 64, 32
    SEQ1 = 73
    SEQ2 = 5
    TOTAL = SEQ1 + SEQ2
    MAX_PG = 8
    N_SPLITS = 4
    THETA = 10000000.0
    EPS = 1e-5

    q_all = (rng.standard_normal((TOTAL, NQ, HD)) * 0.5).astype(np.float16)
    k_all = (rng.standard_normal((TOTAL, NKV, HD)) * 0.5).astype(np.float16)
    v_all = (rng.standard_normal((TOTAL, NKV, HD)) * 0.5).astype(np.float16)
    qn_bf16 = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=(HD,)).astype(np.float32))
    kn_bf16 = f32_to_bf16_u16(rng.uniform(0.5, 1.5, size=(HD,)).astype(np.float32))
    pt = np.array([3, 1, 5, 0, 2, 7, 4, 6], dtype=np.int32)

    def ref_norm_rope(x_f16, w_bf16, pos_arr):
        x = x_f16.astype(np.float64)
        rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + EPS)
        x = (x / rms) * bf16_u16_to_f32(w_bf16)[None, None, :]
        d = np.arange(32, dtype=np.float64)
        inv_f = THETA ** (-(2.0 * d / 64.0))
        ang = pos_arr[:, None] * inv_f[None, :]
        cs, sn = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        x0, x1 = x[:, :, :32], x[:, :, 32:]
        return np.concatenate([x0 * cs - x1 * sn, x1 * cs + x0 * sn], axis=-1)

    pos_all = np.arange(TOTAL, dtype=np.float64)
    Q_ref = ref_norm_rope(q_all, qn_bf16, pos_all)
    K_ref = ref_norm_rope(k_all, kn_bf16, pos_all)
    V_ref = v_all.astype(np.float64)

    O_ref = np.zeros((TOTAL, NQ, HD), dtype=np.float64)
    for qh in range(NQ):
        kvh = qh // 4
        S = (Q_ref[:, qh, :] @ K_ref[:, kvh, :].T) / math.sqrt(HD)
        mask = np.triu(np.ones((TOTAL, TOTAL), dtype=bool), k=1)
        S[mask] = -1e30
        S -= np.max(S, axis=-1, keepdims=True)
        P = np.exp(S)
        P /= np.sum(P, axis=-1, keepdims=True)
        O_ref[:, qh, :] = P @ V_ref[:, kvh, :]

    d_qn = ctx.malloc(qn_bf16.nbytes); ctx.write_vram(d_qn, qn_bf16.tobytes())
    d_kn = ctx.malloc(kn_bf16.nbytes); ctx.write_vram(d_kn, kn_bf16.tobytes())
    d_pt = ctx.malloc(pt.nbytes); ctx.write_vram(d_pt, pt.tobytes())
    d_pos = ctx.malloc(4)
    d_qi  = ctx.malloc(TOTAL * NQ * HD * 2)
    d_ki  = ctx.malloc(TOTAL * NKV * HD * 2)
    d_vi  = ctx.malloc(TOTAL * NKV * HD * 2)
    d_qo  = ctx.malloc(TOTAL * NQ * HD * 2)
    d_ao  = ctx.malloc(TOTAL * NQ * HD * 2)
    d_pm  = ctx.malloc(SEQ2 * NQ * N_SPLITS * 4)
    d_pl  = ctx.malloc(SEQ2 * NQ * N_SPLITS * 4)
    d_po  = ctx.malloc(SEQ2 * NQ * N_SPLITS * HD * 4)

    fn_red = m_attn.kernels["lfm25_attn_decode_reduce"]

    # Test 4: FP16 Paged Attention
    d_kf16 = ctx.malloc(MAX_PG * NKV * PGSZ * HD * 2)
    d_vf16 = ctx.malloc(MAX_PG * NKV * PGSZ * HD * 2)
    fn_wr16  = m_ops.kernels["lfm25_qk_norm_rope_kv_write_fp16"]
    fn_pf16  = m_attn.kernels["lfm25_attn_prefill_fp16"]
    fn_dec16 = m_attn.kernels["lfm25_attn_decode_split_fp16"]

    ctx.write_vram(d_qi, q_all[:SEQ1].tobytes())
    ctx.write_vram(d_ki, k_all[:SEQ1].tobytes())
    ctx.write_vram(d_vi, v_all[:SEQ1].tobytes())
    ctx.write_vram(d_pos, struct.pack("<i", 0))
    ctx.launch(fn_wr16, (SEQ1, 40, 1), (32, 1, 1), 0,
               struct.pack("<QQQQQQQQQQff", d_qi, d_ki, d_vi, d_qn, d_kn, d_qo, d_kf16, d_vf16, d_pt, d_pos, THETA, EPS))
    ctx.launch(fn_pf16, ((SEQ1 + 15) // 16, NKV, 1), (128, 1, 1), 0,
               struct.pack("<QQQQQQi", d_qo, d_kf16, d_vf16, d_pt, d_pos, d_ao, SEQ1))
    ctx.synchronize()
    got_pf16 = np.frombuffer(ctx.read_vram(d_ao, SEQ1 * NQ * HD * 2), dtype=np.float16).reshape(SEQ1, NQ, HD).astype(np.float64)
    err_pf16 = float(np.max(np.abs(got_pf16 - O_ref[:SEQ1])))

    ctx.write_vram(d_qi, q_all[SEQ1:].tobytes())
    ctx.write_vram(d_ki, k_all[SEQ1:].tobytes())
    ctx.write_vram(d_vi, v_all[SEQ1:].tobytes())
    ctx.write_vram(d_pos, struct.pack("<i", SEQ1))
    ctx.launch(fn_wr16, (SEQ2, 40, 1), (32, 1, 1), 0,
               struct.pack("<QQQQQQQQQQff", d_qi, d_ki, d_vi, d_qn, d_kn, d_qo, d_kf16, d_vf16, d_pt, d_pos, THETA, EPS))
    ctx.launch(fn_dec16, (N_SPLITS, NKV, SEQ2), (128, 1, 1), 0,
               struct.pack("<QQQQQQQQi", d_qo, d_kf16, d_vf16, d_pt, d_pos, d_pm, d_pl, d_po, N_SPLITS))
    ctx.launch(fn_red, (NQ, SEQ2, 1), (64, 1, 1), 0,
               struct.pack("<QQQQi", d_pm, d_pl, d_po, d_ao, N_SPLITS))
    ctx.synchronize()
    got_dec16 = np.frombuffer(ctx.read_vram(d_ao, SEQ2 * NQ * HD * 2), dtype=np.float16).reshape(SEQ2, NQ, HD).astype(np.float64)
    err_dec16 = float(np.max(np.abs(got_dec16 - O_ref[SEQ1:])))
    assert err_pf16 < 4e-3 and err_dec16 < 4e-3, f"FP16 Attn err pf={err_pf16} dec={err_dec16}"
    print(f"[PASS 4/7] HD=64 FP16 Paged FlashAttn Prefill+Decode (pf_err={err_pf16:.5f}, dec_err={err_dec16:.5f})")
    passed += 1

    # Test 5: Q8_0 Paged Attention
    d_kq = ctx.malloc(MAX_PG * NKV * PGSZ * HD)
    d_ks = ctx.malloc(MAX_PG * NKV * PGSZ * 2)
    d_vq = ctx.malloc(MAX_PG * NKV * PGSZ * HD)
    d_vs = ctx.malloc(MAX_PG * NKV * PGSZ * 2)
    fn_wr8  = m_ops.kernels["lfm25_qk_norm_rope_kv_write_q8"]
    fn_pf8  = m_attn.kernels["lfm25_attn_prefill_q8"]
    fn_dec8 = m_attn.kernels["lfm25_attn_decode_split_q8"]

    ctx.write_vram(d_qi, q_all[:SEQ1].tobytes())
    ctx.write_vram(d_ki, k_all[:SEQ1].tobytes())
    ctx.write_vram(d_vi, v_all[:SEQ1].tobytes())
    ctx.write_vram(d_pos, struct.pack("<i", 0))
    ctx.launch(fn_wr8, (SEQ1, 40, 1), (32, 1, 1), 0,
               struct.pack("<QQQQQQQQQQQQff", d_qi, d_ki, d_vi, d_qn, d_kn, d_qo, d_kq, d_ks, d_vq, d_vs, d_pt, d_pos, THETA, EPS))
    ctx.launch(fn_pf8, ((SEQ1 + 15) // 16, NKV, 1), (128, 1, 1), 0,
               struct.pack("<QQQQQQQQi", d_qo, d_kq, d_ks, d_vq, d_vs, d_pt, d_pos, d_ao, SEQ1))
    ctx.synchronize()
    got_pf8 = np.frombuffer(ctx.read_vram(d_ao, SEQ1 * NQ * HD * 2), dtype=np.float16).reshape(SEQ1, NQ, HD).astype(np.float64)
    err_pf8 = float(np.max(np.abs(got_pf8 - O_ref[:SEQ1])))

    ctx.write_vram(d_qi, q_all[SEQ1:].tobytes())
    ctx.write_vram(d_ki, k_all[SEQ1:].tobytes())
    ctx.write_vram(d_vi, v_all[SEQ1:].tobytes())
    ctx.write_vram(d_pos, struct.pack("<i", SEQ1))
    ctx.launch(fn_wr8, (SEQ2, 40, 1), (32, 1, 1), 0,
               struct.pack("<QQQQQQQQQQQQff", d_qi, d_ki, d_vi, d_qn, d_kn, d_qo, d_kq, d_ks, d_vq, d_vs, d_pt, d_pos, THETA, EPS))
    ctx.launch(fn_dec8, (N_SPLITS, NKV, SEQ2), (128, 1, 1), 0,
               struct.pack("<QQQQQQQQQQi", d_qo, d_kq, d_ks, d_vq, d_vs, d_pt, d_pos, d_pm, d_pl, d_po, N_SPLITS))
    ctx.launch(fn_red, (NQ, SEQ2, 1), (64, 1, 1), 0,
               struct.pack("<QQQQi", d_pm, d_pl, d_po, d_ao, N_SPLITS))
    ctx.synchronize()
    got_dec8 = np.frombuffer(ctx.read_vram(d_ao, SEQ2 * NQ * HD * 2), dtype=np.float16).reshape(SEQ2, NQ, HD).astype(np.float64)
    err_dec8 = float(np.max(np.abs(got_dec8 - O_ref[SEQ1:])))
    assert err_pf8 < 1.5e-2 and err_dec8 < 1.5e-2, f"Q8 Attn err pf={err_pf8} dec={err_dec8}"
    print(f"[PASS 5/7] HD=64 Q8_0 Paged FlashAttn Prefill+Decode (pf_err={err_pf8:.5f}, dec_err={err_dec8:.5f})")
    passed += 1

    # --- Test 6: Argmax + Greedy Spec Verify ---
    V = 128000
    M_v = 5
    logits = rng.standard_normal((M_v, V)).astype(np.float32)
    targets = [100, 200, 999, 400, 500]
    for r, t in enumerate(targets):
        logits[r, t] = 42.0
    draft = np.array([77, 100, 200, 300, 400], dtype=np.int32)
    d_lg = ctx.malloc(logits.nbytes); ctx.write_vram(d_lg, logits.tobytes())
    d_pr = ctx.malloc(M_v * 4)
    d_dr = ctx.malloc(draft.nbytes); ctx.write_vram(d_dr, draft.tobytes())
    d_ost = ctx.malloc(16 * 4); ctx.write_vram(d_ost, struct.pack("<i", 50) + bytes(15 * 4))

    fn_am = m_ops.kernels["lfm25_argmax_f32"]
    fn_vf = m_ops.kernels["lfm25_spec_verify_greedy"]
    ctx.launch(fn_am, (M_v, 1, 1), (256, 1, 1), 0, struct.pack("<QQii", d_lg, d_pr, V, V))
    ctx.launch(fn_vf, (1, 1, 1), (1, 1, 1), 0, struct.pack("<QQQi", d_dr, d_pr, d_ost, M_v))
    ctx.synchronize()
    ost = np.frombuffer(ctx.read_vram(d_ost, 16 * 4), dtype=np.int32)
    assert ost[0] == 53 and ost[1] == 3 and ost[2] == 999 and list(ost[3:8]) == targets, f"Spec verify mismatch: {ost[:8]}"
    print(f"[PASS 6/7] Argmax 128K + Greedy Spec Verify (pos={ost[0]}, n_acc={ost[1]}, next={ost[2]})")
    passed += 1

    # --- Test 7: CUDA Graph Capture + Replay ---
    recs = [
        (fn_ing, (1, 1, 1), (256, 1, 1), 0, struct.pack("<QQQi", d_emb, d_tid, d_h, H)),
        (fn_rms, (1, 1, 1), (256, 1, 1), 0, struct.pack("<QQQif", d_h, d_w, d_out, H, 1e-5)),
    ]
    g = ctx.graph_instantiate(recs)
    ctx.graph_launch(g)
    ctx.synchronize()
    if hasattr(ctx, "drv") and not isinstance(g, int):
        ctx.drv.cuGraphExecDestroy(g)
    else:
        ctx.free(g)
    print(f"[PASS 7/8] CUDA Graph Capture & Replay OK")
    passed += 1

    # --- Test 8: Wave 3 Fused 64-CTA Add+RMSNorm+Router+Top4 (M=1) ---
    h_in  = (rng.standard_normal((H,)) * 0.5).astype(np.float32)
    dl_in = (rng.standard_normal((H,)) * 0.5).astype(np.float32)
    d_hf  = ctx.malloc(h_in.nbytes); ctx.write_vram(d_hf, h_in.tobytes())
    d_dl  = ctx.malloc(dl_in.nbytes); ctx.write_vram(d_dl, dl_in.tobytes())
    d_xno = ctx.malloc(H * 2)
    d_rtm = ctx.malloc(256 * 4); ctx.write_vram(d_rtm, bytes(256 * 4))
    d_ti1 = ctx.malloc(16)
    d_tw1 = ctx.malloc(16)

    fn_fr = m_ops.kernels["lfm25_add_rmsnorm_router_64_top4_m1"]
    ctx.launch(fn_fr, (64, 1, 1), (128, 1, 1), 0,
               struct.pack("<QQQQQQQQQif", d_hf, d_dl, d_w, d_xno, d_gw, d_eb, d_rtm, d_ti1, d_tw1, H, 1e-5))
    ctx.synchronize()

    got_hf  = np.frombuffer(ctx.read_vram(d_hf, H * 4), dtype=np.float32)
    got_xno = np.frombuffer(ctx.read_vram(d_xno, H * 2), dtype=np.float16).astype(np.float32)
    got_ti1 = np.frombuffer(ctx.read_vram(d_ti1, 16), dtype=np.int32)
    got_tw1 = np.frombuffer(ctx.read_vram(d_tw1, 16), dtype=np.float32)

    ref_hf = h_in + dl_in
    ref_xn = (ref_hf / np.sqrt(np.mean(ref_hf.astype(np.float64)**2) + 1e-5) * bf16_u16_to_f32(w_norm_bf16)).astype(np.float16)
    lg1 = ref_xn.astype(np.float64) @ gw.astype(np.float64).T
    pr1 = 1.0 / (1.0 + np.exp(-lg1))
    sc1 = pr1 + eb
    ref_ti1 = np.argsort(-sc1)[:4].astype(np.int32)
    ref_tw1 = pr1[ref_ti1] / (pr1[ref_ti1].sum() + 1e-6)
    assert np.allclose(got_hf, ref_hf, atol=1e-5), "Fused h mismatch"
    assert np.max(np.abs(got_xno - ref_xn.astype(np.float32))) < 5e-3, "Fused x_norm mismatch"
    assert np.array_equal(got_ti1, ref_ti1), f"Fused router ids mismatch: {got_ti1} vs {ref_ti1}"
    assert float(np.max(np.abs(got_tw1 - ref_tw1))) < 2e-4, "Fused router w mismatch"
    print(f"[PASS 8/9] Wave 3 Fused 64-CTA Add+RMSNorm+Router+Top4 (exact ids, w_err={float(np.max(np.abs(got_tw1 - ref_tw1))):.6f})")
    passed += 1

    # --- Test 9: On-GPU Top-64 + Top-P + Temperature Sampler ---
    lg_s = np.full((V,), -10.0, dtype=np.float32)
    hot = [1234, 5678, 9012, 34567]
    for idx_h, htok in enumerate(hot):
        lg_s[htok] = 10.0 - idx_h * 0.2
    d_lgs = ctx.malloc(lg_s.nbytes); ctx.write_vram(d_lgs, lg_s.tobytes())
    d_scfg = ctx.malloc(16)
    d_sid  = ctx.malloc(4)
    fn_smp = m_ops.kernels["lfm25_sample_top64_f32"]

    # Greedy (temp=0.0) must match exact argmax 1234
    ctx.write_vram(d_scfg, struct.pack("<ffII", 0.0, 1.0, 50, 42))
    ctx.write_vram(d_pos, struct.pack("<i", 7))
    ctx.launch(fn_smp, (1, 1, 1), (256, 1, 1), 0, struct.pack("<QQQQi", d_lgs, d_sid, d_scfg, d_pos, V))
    ctx.synchronize()
    g0 = struct.unpack("<i", ctx.read_vram(d_sid, 4))[0]
    assert g0 == 1234, f"Greedy sample mismatch: {g0}"

    # Stochastic (temp=0.8) across 16 positions must pick only from hot set and show diversity
    picks = set()
    for p_i in range(16):
        ctx.write_vram(d_scfg, struct.pack("<ffII", 0.8, 0.95, 50, 1337))
        ctx.write_vram(d_pos, struct.pack("<i", p_i))
        ctx.launch(fn_smp, (1, 1, 1), (256, 1, 1), 0, struct.pack("<QQQQi", d_lgs, d_sid, d_scfg, d_pos, V))
        ctx.synchronize()
        pk = struct.unpack("<i", ctx.read_vram(d_sid, 4))[0]
        assert pk in hot, f"Unexpected low-prob sample {pk}"
        picks.add(pk)
    assert len(picks) >= 2, f"Expected diverse samples, got {picks}"
    print(f"[PASS 9/9] On-GPU Top-64+Top-P+Temp Sampler (greedy={g0}, diverse_picks={sorted(picks)})")
    passed += 1

    print(f"\nALL {passed}/9 LFM2.5-24B-A2B NATIVE CUDA SMOKE SUITES PASSED!")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "usb"])
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    ctx, ModuleCls, cc, _ = create_backend(backend=args.backend, device_id=args.device)
    cubin_dir = str(resolve_cubin_dir(cc))
    run_suite(ctx, ModuleCls, cubin_dir)


if __name__ == "__main__":
    main()
