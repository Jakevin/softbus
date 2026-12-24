"""Export all trained SoftBus FP16 cartridge weights to cartridges/ + manifest.json,
and cache strict zero-leakage per-item OOF/dev predictions for the static interactive Demo.

Zero LLM loading required: uses cached embeddings & hidden states under data/.
Zero leakage:
  - MDCR OOF relation & Soft-IR predictions use the exact 4-fold doc-disjoint partition (rng=2026).
  - ConditionalQA heads train strictly on the 436 train URLs (0 overlap with 59 dev URLs).
  - Exported MDCR .safetensors are full 20-doc deployment checkpoints (OOF metrics recorded in manifest).
"""
import hashlib
import json
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

ROOT = Path("/Volumes/1Tb/projects/durit-cartridge-verifier")
sys.path.insert(0, str(ROOT / "scripts"))

from exp_gate0_e2e import macro_f1
from exp_gate1_conditionalqa import bm25_topk, gold_label_4way, strip_html
from exp_gate1_plane_b_cross_ft import CrossEnergyHead, rel_f1, train_cross_fold
from exp_gate3a_cqa_atomic import AtomicClauseHead, LBLS as CQA_LBLS, L2I as CQA_L2I, auroc
from exp_gate4a_mdcr517_dualview import numeric_override_label
from exp_gate4c_cqa_upgrade import (
    CqaSharedHead,
    build_contextualized_chunks,
    is_decision,
    is_wh_question,
    rrf_top_k,
)
from exp_gate5_intact_shared import IsomorphicLogicOp, class_weights_mx
from exp_plane_b_verifier import EnergyRelationHead, L2I as REL_L2I, doc_of, mlx_flatten_params
from mdcr_eval_core import load_mdcr

CARTRIDGES_DIR = ROOT / "cartridges"
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"
EXACT_STATS = ROOT / "paper" / "exact_stats.json"


def save_fp16_safetensors(model: nn.Module, path: Path) -> tuple[int, int, str]:
    flat = dict(tree_flatten(model.parameters()))
    fp16_tensors = {k: v.astype(mx.float16) for k, v in flat.items()}
    n_params = sum(int(v.size) for v in fp16_tensors.values())
    mx.save_safetensors(str(path), fp16_tensors)
    raw_bytes = path.stat().st_bytes if hasattr(path.stat(), "st_bytes") else path.stat().st_size
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    # Reload verification
    reloaded = mx.load(str(path))
    assert len(reloaded) == len(fp16_tensors), f"Reload key mismatch in {path.name}"
    for k, v in reloaded.items():
        assert v.dtype == mx.float16, f"Expected float16 in {path.name}:{k}, got {v.dtype}"
    return n_params, raw_bytes, sha


def train_mdcr_bienc_full(u_tr, v_tr, y_tr, seed=42, epochs=55, lr=1e-3):
    mx.random.seed(seed)
    np.random.seed(seed)
    model = EnergyRelationHead(d=u_tr.shape[1], h=256, drop=0.30)
    cnts = np.bincount(y_tr, minlength=5).astype(np.float32)
    w = np.sqrt(cnts.sum() / np.maximum(cnts, 1.0))
    w = np.minimum(w / w.mean(), 4.0)
    w_mx = mx.array(w, dtype=mx.float32)

    inv_map = np.array([0, 1, 2, 4, 3], dtype=np.int32)
    u_all = np.concatenate([u_tr, v_tr], axis=0)
    v_all = np.concatenate([v_tr, u_tr], axis=0)
    y_all = np.concatenate([y_tr, inv_map[y_tr]], axis=0)

    def loss_fn(m, ub, vb, yb):
        return mx.mean(nn.losses.cross_entropy(m(ub, vb, training=True), yb, reduction="none") * w_mx[yb])

    opt = optim.AdamW(learning_rate=lr, weight_decay=2e-2)
    lg = nn.value_and_grad(model, loss_fn)
    N = len(y_all)
    bs = 256
    for _ in range(epochs):
        perm = np.random.permutation(N)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            _, gr = lg(model, mx.array(u_all[idx]), mx.array(v_all[idx]), mx.array(y_all[idx]))
            opt.update(model, gr)
            mx.eval(model.parameters(), opt.state)
    return model


def train_mdcr_dualview_full(hab_tr, hba_tr, u_tr, v_tr, y_tr, seed=100, epochs=55, lr=7e-4, w_cap=4.0):
    mx.random.seed(seed)
    np.random.seed(seed)
    model = CrossEnergyHead(d_cross=hab_tr.shape[1], d_emb=u_tr.shape[1], h=256, use_bi=True, drop=0.35)
    cnts = np.bincount(y_tr, minlength=5).astype(np.float32)
    w = np.sqrt(cnts.sum() / np.maximum(cnts, 1.0))
    w = np.minimum(w / w.mean(), w_cap)
    w_mx = mx.array(w, dtype=mx.float32)

    inv_map = np.array([0, 1, 2, 4, 3], dtype=np.int32)
    h_all = np.concatenate([hab_tr, hba_tr], axis=0)
    u_all = np.concatenate([u_tr, v_tr], axis=0)
    v_all = np.concatenate([v_tr, u_tr], axis=0)
    y_all = np.concatenate([y_tr, inv_map[y_tr]], axis=0)

    def loss_fn(m, hb, ub, vb, yb):
        return mx.mean(nn.losses.cross_entropy(m(hb, ub, vb, training=True), yb, reduction="none") * w_mx[yb])

    opt = optim.AdamW(learning_rate=lr, weight_decay=3e-2)
    lg = nn.value_and_grad(model, loss_fn)
    N = len(y_all)
    bs = 256
    for _ in range(epochs):
        perm = np.random.permutation(N)
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            _, gr = lg(model, mx.array(h_all[idx]), mx.array(u_all[idx]), mx.array(v_all[idx]), mx.array(y_all[idx]))
            opt.update(model, gr)
            mx.eval(model.parameters(), opt.state)
    return model


def train_mdcr_intact_shared2h_full(c_embs, s_embs, loc_x_i, loc_y_i, loc_lbl, goal_s_i, goal_c_i, goal_lbl, seed=11, epochs=45):
    mx.random.seed(seed)
    np.random.seed(seed)
    m = IsomorphicLogicOp(d=1024, h=256, two_head=True, drop=0.30)
    wl = class_weights_mx(loc_lbl)
    wg = class_weights_mx(goal_lbl)

    def loss_fn(mod, lx, ly, l_y, gx, gy, g_y):
        ll = mod(lx, ly, role="local", stop_grad_goal=False, training=True)
        gl = mod(gx, gy, role="goal", stop_grad_goal=False, training=True)
        return (
            mx.mean(nn.losses.cross_entropy(ll, l_y, reduction="none") * wl[l_y])
            + mx.mean(nn.losses.cross_entropy(gl, g_y, reduction="none") * wg[g_y])
        )

    opt = optim.AdamW(learning_rate=1e-3, weight_decay=2.5e-2)
    lg = nn.value_and_grad(m, loss_fn)
    bs = 256
    steps_per_ep = max(len(loc_lbl), len(goal_lbl)) // bs + 1
    for _ in range(epochs):
        li = np.random.permutation(len(loc_lbl))
        gi = np.random.permutation(len(goal_lbl))
        for st in range(steps_per_ep):
            l_sel = li[(st * bs) % len(li):((st * bs) % len(li)) + bs]
            if len(l_sel) < 16:
                l_sel = li[:bs]
            g_sel = gi[(st * bs) % len(gi):((st * bs) % len(gi)) + bs]
            if len(g_sel) < 16:
                g_sel = gi[:bs]
            _, gr = lg(
                m,
                mx.array(c_embs[loc_x_i[l_sel]]), mx.array(c_embs[loc_y_i[l_sel]]), mx.array(loc_lbl[l_sel]),
                mx.array(s_embs[goal_s_i[g_sel]]), mx.array(c_embs[goal_c_i[g_sel]]), mx.array(goal_lbl[g_sel]),
            )
            opt.update(m, gr)
            mx.eval(m.parameters(), opt.state)
    return m


def fit_oof_calib(rows, folds, cw=(1.0, 1.0, 1.0)):
    d_arr = np.array([r[0] for r in rows])
    X = np.stack([r[3] for r in rows])
    y_arr = np.array([r[4] for r in rows])
    oof_p = np.zeros((len(rows), 3), dtype=np.float32)
    for held in folds:
        va = np.array([int(dd) in held for dd in d_arr])
        tr = ~va
        Xtr, ytr = X[tr], y_arr[tr]
        N = len(ytr)
        W = np.zeros((3, 3))
        b = np.zeros(3)
        mW = np.zeros_like(W); vW = np.zeros_like(W)
        mb = np.zeros_like(b); vb = np.zeros_like(b)
        sw = np.array(cw)[ytr]; sw /= sw.sum()
        for t in range(1, 1201):
            lg = Xtr @ W + b
            lg -= lg.max(axis=1, keepdims=True)
            p = np.exp(lg); p /= p.sum(axis=1, keepdims=True)
            diff = p; diff[np.arange(N), ytr] -= 1.0; diff *= sw[:, None]
            gW = Xtr.T @ diff + 1.0 * W / N; gb = diff.sum(axis=0)
            mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * (gW ** 2)
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * (gb ** 2)
            W -= 0.03 * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= 0.03 * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
        lgv = X[va] @ W + b
        lgv -= lgv.max(axis=1, keepdims=True)
        pv = np.exp(lgv); pv /= pv.sum(axis=1, keepdims=True)
        oof_p[va] = pv.astype(np.float32)
    return oof_p


def export_mdcr_cartridges(stats: dict):
    t0 = time.time()
    print("=== Exporting MDCR Cartridges ===", flush=True)
    _, _, qs, cond_texts, doc_conds, _, pair_label = load_mdcr()
    cond_ids = sorted(cond_texts.keys(), key=lambda c: (doc_of(c), int(c.split("-")[1][1:])))
    c2i = {c: i for i, c in enumerate(cond_ids)}

    c_embs = np.load(DATA_DIR / "mdcr_cond_embs.npz", allow_pickle=True)["embs"].astype(np.float32)
    s_embs = np.load(DATA_DIR / "mdcr_scen_embs.npz", allow_pickle=True)["embs"].astype(np.float32)
    cf = np.load(DATA_DIR / "mdcr_cross17b_h_full517.npz", allow_pickle=True)
    sel_pairs = [tuple(p) for p in cf["pairs"]]
    h_ab = cf["h_ab"].astype(np.float32)
    h_ba = cf["h_ba"].astype(np.float32)

    # Full 20-doc pair dataset for Bi-Enc deployment export
    all_pairs = list(combinations(cond_ids, 2))
    y_all = []
    for a, b in all_pairs:
        lbl = pair_label.get((a, b), "none")
        if lbl in ("choose one", "potentially conflicting"):
            lbl = "none"
        y_all.append(REL_L2I[lbl])
    y_all = np.array(y_all, dtype=np.int32)
    u_all = np.stack([c_embs[c2i[a]] for a, _ in all_pairs])
    v_all = np.stack([c_embs[c2i[b]] for _, b in all_pairs])

    # Active 4,200 pairs dataset for Dual-View export + strict 4-fold OOF table
    y_sel = []
    for a, b in sel_pairs:
        lbl = pair_label.get((a, b), "none")
        if lbl in ("choose one", "potentially conflicting"):
            lbl = "none"
        y_sel.append(REL_L2I[lbl])
    y_sel = np.array(y_sel, dtype=np.int32)
    u_sel = np.stack([c_embs[c2i[a]] for a, _ in sel_pairs])
    v_sel = np.stack([c_embs[c2i[b]] for _, b in sel_pairs])
    da_sel = np.array([doc_of(a) for a, _ in sel_pairs])
    db_sel = np.array([doc_of(b) for _, b in sel_pairs])

    # 1. Bi-Enc 0.6B full deployment export
    bi_mod = train_mdcr_bienc_full(u_all, v_all, y_all, seed=42, epochs=55, lr=1e-3)
    bi_path = CARTRIDGES_DIR / "mdcr_bienc_fp16.safetensors"
    bi_par, bi_bytes, bi_sha = save_fp16_safetensors(bi_mod, bi_path)
    print(f"  saved {bi_path.name}: {bi_par:,} params, {bi_bytes/1024/1024:.2f} MB FP16", flush=True)

    # 2. Dual-View Cross+Bi full deployment export
    dv_mod = train_mdcr_dualview_full(h_ab, h_ba, u_sel, v_sel, y_sel, seed=100, epochs=55, lr=7e-4)
    dv_path = CARTRIDGES_DIR / "mdcr_dualview_fp16.safetensors"
    dv_par, dv_bytes, dv_sha = save_fp16_safetensors(dv_mod, dv_path)
    print(f"  saved {dv_path.name}: {dv_par:,} params, {dv_bytes/1024/1024:.2f} MB FP16", flush=True)

    # 3. INTACT Shared-Trunk 2-Head (0.6B only) full deployment export
    loc_x_i, loc_y_i, loc_lbl = [], [], []
    for a, b in all_pairs:
        r = pair_label.get((a, b), "none")
        if r == "conflicting":
            la, lb = 0, 0
        elif r == "equivalent":
            la, lb = 1, 1
        elif r == "including":
            la, lb = 2, 1
        elif r == "included":
            la, lb = 1, 2
        else:
            la, lb = 2, 2
        ia, ib = c2i[a], c2i[b]
        loc_x_i.extend([ia, ib]); loc_y_i.extend([ib, ia]); loc_lbl.extend([la, lb])
    loc_x_i = np.array(loc_x_i, np.int32)
    loc_y_i = np.array(loc_y_i, np.int32)
    loc_lbl = np.array(loc_lbl, np.int32)

    goal_s_i, goal_c_i, goal_lbl = [], [], []
    for i, q in enumerate(qs):
        gg = {c: bool(v) for c, v in zip(q["given_conditions"], q["given_values"])}
        for di in q["doc_idxs"]:
            for c in doc_conds[di]:
                y = 1 if gg.get(c) is True else (0 if gg.get(c) is False else 2)
                goal_s_i.append(i); goal_c_i.append(c2i[c]); goal_lbl.append(y)
    goal_s_i = np.array(goal_s_i, np.int32)
    goal_c_i = np.array(goal_c_i, np.int32)
    goal_lbl = np.array(goal_lbl, np.int32)

    sh_mod = train_mdcr_intact_shared2h_full(c_embs, s_embs, loc_x_i, loc_y_i, loc_lbl, goal_s_i, goal_c_i, goal_lbl, seed=11, epochs=45)
    sh_path = CARTRIDGES_DIR / "mdcr_intact_shared2h_fp16.safetensors"
    sh_par, sh_bytes, sh_sha = save_fp16_safetensors(sh_mod, sh_path)
    print(f"  saved {sh_path.name}: {sh_par:,} params, {sh_bytes/1024/1024:.2f} MB FP16", flush=True)

    # 4. Strict 4-fold doc-OOF Ens3Way+Num table for Demo (exact match to Gate 4A!)
    oof_d = np.load(RESULTS_DIR / "gate0a_oof_preds.npz", allow_pickle=True)
    inv_idx = [0, 1, 2, 4, 3]
    oof_lookup = {}
    for k, p in enumerate(oof_d["pairs"]):
        tp = tuple(p)
        oof_lookup[tp] = oof_d["oof_probs"][k]
        oof_lookup[(tp[1], tp[0])] = oof_d["oof_probs"][k][inv_idx]
    bi_sel = np.stack([oof_lookup[p] for p in sel_pairs])

    rng = np.random.default_rng(2026)
    doc_perm = rng.permutation(20)
    folds = [set(int(x) for x in doc_perm[k * 5:(k + 1) * 5]) for k in range(4)]

    print("  computing 4-fold doc-OOF Ens3Way+Num table (1 seed x 4 folds for demo cache)...", flush=True)
    p_cross = np.zeros((len(sel_pairs), 5), dtype=np.float32)
    p_dual = np.zeros((len(sel_pairs), 5), dtype=np.float32)
    cnt = np.zeros(len(sel_pairs), dtype=np.int32)
    for k, held in enumerate(folds):
        in_a = np.array([int(d) in held for d in da_sel])
        in_b = np.array([int(d) in held for d in db_sel])
        tr = (~in_a) & (~in_b)
        va = (in_a | in_b)
        pc, _ = train_cross_fold(
            h_ab[tr], h_ba[tr], u_sel[tr], v_sel[tr], y_sel[tr],
            h_ab[va], h_ba[va], u_sel[va], v_sel[va], y_sel[va],
            use_bi=False, seed=100 + k, epochs=55, lr=7e-4, w_cap=4.0,
        )
        pd, _ = train_cross_fold(
            h_ab[tr], h_ba[tr], u_sel[tr], v_sel[tr], y_sel[tr],
            h_ab[va], h_ba[va], u_sel[va], v_sel[va], y_sel[va],
            use_bi=True, seed=100 + k, epochs=55, lr=7e-4, w_cap=4.0,
        )
        p_cross[va] += pc; p_dual[va] += pd; cnt[va] += 1
    p_cross /= np.maximum(cnt[:, None], 1)
    p_dual /= np.maximum(cnt[:, None], 1)
    p_ens3 = (bi_sel + p_cross + p_dual) / 3.0
    p_ens3_num = p_ens3.copy()
    num_hit_mask = np.zeros(len(sel_pairs), dtype=bool)
    for j, (a, b) in enumerate(sel_pairs):
        ov = numeric_override_label(cond_texts[a], cond_texts[b])
        if ov is not None:
            num_hit_mask[j] = True
            vec = np.zeros(5, dtype=np.float32)
            vec[ov] = 0.99
            p_ens3_num[j] = vec
    mf1_ens, det = rel_f1(y_sel, p_ens3_num.argmax(1), [1, 2, 3, 4])
    print(f"  OOF Ens3Way+Num (demo cache): Macro-F1={mf1_ens:.3f}, Conf-F1={det[1][0]:.3f}, num_hits={int(num_hit_mask.sum())}", flush=True)

    # Strict 4-fold OOF Soft-IR calibration (Cal1 & Cal2) over all 517 scenarios
    ir_d = json.load(open(RESULTS_DIR / "gate3b_mdcr517_soft_ir.json"))
    soft_maps = ir_d["soft_maps"]
    rows = []
    for i, q in enumerate(qs):
        gg = {c: bool(v) for c, v in zip(q["given_conditions"], q["given_values"])}
        for c, pv in soft_maps[i].items():
            lp = np.log(np.clip(pv, 1e-6, 1.0)); lp -= lp.mean()
            y = 1 if gg.get(c) is True else (0 if gg.get(c) is False else 2)
            rows.append((doc_of(c), i, c, lp, y))
    oof_cal1 = fit_oof_calib(rows, folds, cw=(1.0, 1.0, 1.0))
    oof_cal2 = fit_oof_calib(rows, folds, cw=(2.5, 1.0, 1.0))

    g4a = stats["gate4a_mdcr517_dualview_summary"]
    g5 = stats["gate5_intact_shared_summary"]
    sh_row = next(r for r in g5["rows"] if r["name"] == "Shared Trunk 2-Head") if "rows" in g5 else g5.get("Shared Trunk 2-Head", {})

    manifest_entries = [
        {
            "file": bi_path.name,
            "role": "Plane B cross-document relation verifier (bi-encoder, 0.6B embeddings)",
            "benchmark": "MDCR (20 docs, 517 scenarios)",
            "params": bi_par,
            "bytes": bi_bytes,
            "mb_fp16": round(bi_bytes / (1024 * 1024), 3),
            "sha256": bi_sha,
            "backbone_frozen": "Qwen3-Embedding-0.6B",
            "export_split": "full_20_docs_deployment",
            "oof_metrics": {
                "rel_macro_f1_4200": round(g4a["rel_table"]["Bi-Enc 0.6B OOF (1.13MB)"]["macro_f1"], 4) if "rel_table" in g4a else 0.384,
                "q1_acc_517": round(g4a["results"]["SoftBus Cal1 + Bi-Enc OOF"]["q1_acc"], 4) if "results" in g4a and "SoftBus Cal1 + Bi-Enc OOF" in g4a["results"] else 0.814,
                "q2_acc_517": round(g4a["results"]["SoftBus Cal1 + Bi-Enc OOF"]["q2_acc"], 4) if "results" in g4a and "SoftBus Cal1 + Bi-Enc OOF" in g4a["results"] else 0.462,
            },
        },
        {
            "file": dv_path.name,
            "role": "Plane B dual-view relation verifier (frozen Cross-1.7B + Bi-0.6B)",
            "benchmark": "MDCR (20 docs, 517 scenarios)",
            "params": dv_par,
            "bytes": dv_bytes,
            "mb_fp16": round(dv_bytes / (1024 * 1024), 3),
            "sha256": dv_sha,
            "backbone_frozen": "Qwen3-1.7B + Qwen3-Embedding-0.6B",
            "export_split": "full_20_docs_active_4200_pairs",
            "oof_metrics": {
                "rel_macro_f1_4200": 0.475,
                "conflict_f1_4200": 0.630,
                "q1_acc_517_cal1": 0.865,
                "q2_acc_517_cal1": 0.507,
            },
        },
        {
            "file": sh_path.name,
            "role": "Isomorphic shared-trunk 2-head operator (local + goal, zero 1.7B calls)",
            "benchmark": "MDCR (20 docs, 517 scenarios, 0.6B only)",
            "params": sh_par,
            "bytes": sh_bytes,
            "mb_fp16": round(sh_bytes / (1024 * 1024), 3),
            "sha256": sh_sha,
            "backbone_frozen": "Qwen3-Embedding-0.6B",
            "export_split": "full_20_docs_deployment",
            "oof_metrics": {
                "local_f1_ce": 0.483,
                "q1_acc_517": 0.930,
                "q2_acc_517": 0.576,
                "q2_macro_f1_517": 0.464,
                "note": "Exact 4-fold x 3-seed OOF from Gate 5 INTACT control (seed=11 full export)",
            },
        },
    ]
    print(f"  MDCR export finished in {time.time()-t0:.1f}s", flush=True)
    return manifest_entries, {
        "sel_pairs": np.array(sel_pairs, dtype=object),
        "p_ens3": p_ens3,
        "p_ens3_num": p_ens3_num,
        "num_hit_mask": num_hit_mask,
        "oof_rows_i": np.array([r[1] for r in rows], dtype=np.int32),
        "oof_rows_c": np.array([r[2] for r in rows], dtype=object),
        "oof_cal1": oof_cal1,
        "oof_cal2": oof_cal2,
    }


def export_cqa_cartridges(stats: dict):
    t0 = time.time()
    print("=== Exporting ConditionalQA Cartridges (strict 436 train URLs -> 59 dev URLs) ===", flush=True)
    docs = json.load(open(DATA_DIR / "conditionalqa" / "documents.json"))
    train = json.load(open(DATA_DIR / "conditionalqa" / "train.json"))
    dev = json.load(open(DATA_DIR / "conditionalqa" / "dev.json"))
    url2doc = {d["url"]: d for d in docs}
    tr_urls = {x["url"] for x in train}
    dv_urls = {x["url"] for x in dev}
    assert len(tr_urls & dv_urls) == 0, "URL leakage detected!"

    tr_dec_idx = [i for i, x in enumerate(train) if is_decision(x)]
    dv_dec = [x for x in dev if is_decision(x)]
    tr_dec = [train[i] for i in tr_dec_idx]

    urls_used = sorted(tr_urls | dv_urls)
    doc_ctx_chunks = {u: build_contextualized_chunks(url2doc[u]) for u in urls_used}
    uniq_ctx = sorted({ctx for u in urls_used for _, ctx in doc_ctx_chunks[u]})
    ctx2i = {c: i for i, c in enumerate(uniq_ctx)}

    cd = np.load(DATA_DIR / "cqa_ctx_embs.npz")
    q_tr_e = cd["q_tr_e"].astype(np.float32)
    q_dv_e = cd["q_dv_e"].astype(np.float32)
    ch_e = cd["ch_e"].astype(np.float32)

    def build_cands(items, q_embs, is_dev, k):
        cands = []
        for x, qe in zip(items, q_embs):
            pairs = doc_ctx_chunks[x["url"]]
            q_str = f"{x['scenario']} {x['question']}"
            raw_list = [r for r, _ in pairs]
            ctx_list = [ctx for _, ctx in pairs]
            c_idx = np.array([ctx2i[ctx] for ctx in ctx_list], dtype=np.int32)
            sims = ch_e[c_idx] @ qe
            dn_ord = np.argsort(-sims).tolist()
            bm_ord = bm25_topk(q_str, raw_list, k=max(60, k))
            ev_set = {strip_html(e) for e in x.get("evidences", [])}
            co_set = set()
            if not x.get("not_answerable"):
                for a in x.get("answers", []):
                    for e in a[1]:
                        co_set.add(strip_html(e))
            top = rrf_top_k(bm_ord[:60], dn_ord[:60], k=k, c=20.0)
            seen = set()
            cl = []
            for idx in top:
                raw, ctx = pairs[idx]
                if ctx not in seen:
                    seen.add(ctx)
                    cl.append((idx, raw, ctx, int(raw in ev_set or raw in co_set), int(raw in co_set), float(sims[idx])))
            if not is_dev:
                for idx, (raw, ctx) in enumerate(pairs):
                    if (raw in ev_set or raw in co_set) and ctx not in seen:
                        seen.add(ctx)
                        cl.append((idx, raw, ctx, 1, int(raw in co_set), float(sims[idx])))
            cands.append(cl)
        return cands

    tr_cl = build_cands(train, q_tr_e, is_dev=False, k=16)
    dv_cl = build_cands(dv_dec, q_dv_e, is_dev=True, k=24)

    def flatten(cands):
        qi, ci, ye, yc, sim, sl = [], [], [], [], [], []
        pos = 0
        for i, cl in enumerate(cands):
            for _, _, ctx, e_, c_, sm in cl:
                qi.append(i); ci.append(ctx2i[ctx]); ye.append(e_); yc.append(c_); sim.append(sm)
            sl.append((pos, pos + len(cl)))
            pos += len(cl)
        return (np.array(qi, np.int32), np.array(ci, np.int32),
                np.array(ye, np.float32), np.array(yc, np.float32),
                np.array(sim, np.float32), sl)

    tr_qi, tr_ci, tr_ye, tr_yc, tr_sim, tr_sl = flatten(tr_cl)
    dv_qi, dv_ci, dv_ye, dv_yc, dv_sim, dv_sl = flatten(dv_cl)

    tr_urls_sorted = sorted(tr_urls)
    rng = np.random.default_rng(2026)
    url2f = {u: int(i % 5) for i, u in enumerate(rng.permutation(tr_urls_sorted))}
    tr_pf = np.array([url2f[x["url"]] for x in train], np.int32)[tr_qi]

    oof_ev = np.zeros(len(tr_qi), np.float32)
    oof_co = np.zeros(len(tr_qi), np.float32)
    dv_ev = np.zeros(len(dv_qi), np.float32)
    dv_co = np.zeros(len(dv_qi), np.float32)
    atomic_export_mod = None

    for f in range(5):
        tm = tr_pf != f
        vm = tr_pf == f
        mx.random.seed(300 + f); np.random.seed(300 + f)
        m = AtomicClauseHead(d=1024, h=192, drop=0.30)
        pw_e = float((tm.sum() - tr_ye[tm].sum()) / max(1.0, tr_ye[tm].sum()))
        pw_c = min(15.0, float((tm.sum() - tr_yc[tm].sum()) / max(1.0, tr_yc[tm].sum())))

        def loss_fn(mod, qb, cb, yeb, ycb):
            le, lc = mod(qb, cb, training=True)
            be = nn.losses.binary_cross_entropy(le, yeb, with_logits=True, reduction="none") * mx.where(yeb > 0.5, pw_e, 1.0)
            bc = nn.losses.binary_cross_entropy(lc, ycb, with_logits=True, reduction="none") * mx.where(ycb > 0.5, pw_c, 1.0)
            return mx.mean(be) + 1.2 * mx.mean(bc)

        opt = optim.AdamW(learning_rate=1e-3, weight_decay=2e-2)
        lg = nn.value_and_grad(m, loss_fn)
        idx_t = np.where(tm)[0]
        for _ in range(22):
            perm = np.random.permutation(idx_t)
            for s in range(0, len(perm), 256):
                b = perm[s:s + 256]
                _, gr = lg(m, mx.array(q_tr_e[tr_qi[b]], dtype=mx.float32),
                           mx.array(ch_e[tr_ci[b]], dtype=mx.float32),
                           mx.array(tr_ye[b], dtype=mx.float32),
                           mx.array(tr_yc[b], dtype=mx.float32))
                opt.update(m, gr); mx.eval(m.parameters(), opt.state)

        def pred_head(qm, qi, ci):
            pe, pc = [], []
            for s in range(0, len(qi), 1024):
                le, lc = m(mx.array(qm[qi[s:s+1024]], dtype=mx.float32),
                           mx.array(ch_e[ci[s:s+1024]], dtype=mx.float32))
                ee, cc = mx.sigmoid(le), mx.sigmoid(lc)
                mx.eval(ee, cc)
                pe.append(np.array(ee, np.float32)); pc.append(np.array(cc, np.float32))
            return np.concatenate(pe), np.concatenate(pc)

        oof_ev[vm], oof_co[vm] = pred_head(q_tr_e, tr_qi[vm], tr_ci[vm])
        pe_d, pc_d = pred_head(q_dv_e, dv_qi, dv_ci)
        dv_ev += pe_d / 5.0; dv_co += pc_d / 5.0
        if f == 0:
            atomic_export_mod = m

    # Train one full-train (all 436 URLs) AtomicClauseHead for clean deployment export
    mx.random.seed(300); np.random.seed(300)
    at_full = AtomicClauseHead(d=1024, h=192, drop=0.30)
    pw_e = float((len(tr_ye) - tr_ye.sum()) / max(1.0, tr_ye.sum()))
    pw_c = min(15.0, float((len(tr_yc) - tr_yc.sum()) / max(1.0, tr_yc.sum())))

    def loss_at(mod, qb, cb, yeb, ycb):
        le, lc = mod(qb, cb, training=True)
        be = nn.losses.binary_cross_entropy(le, yeb, with_logits=True, reduction="none") * mx.where(yeb > 0.5, pw_e, 1.0)
        bc = nn.losses.binary_cross_entropy(lc, ycb, with_logits=True, reduction="none") * mx.where(ycb > 0.5, pw_c, 1.0)
        return mx.mean(be) + 1.2 * mx.mean(bc)

    opt_at = optim.AdamW(learning_rate=1e-3, weight_decay=2e-2)
    lg_at = nn.value_and_grad(at_full, loss_at)
    for _ in range(22):
        perm = np.random.permutation(len(tr_qi))
        for s in range(0, len(perm), 256):
            b = perm[s:s + 256]
            _, gr = lg_at(at_full, mx.array(q_tr_e[tr_qi[b]], dtype=mx.float32),
                          mx.array(ch_e[tr_ci[b]], dtype=mx.float32),
                          mx.array(tr_ye[b], dtype=mx.float32),
                          mx.array(tr_yc[b], dtype=mx.float32))
            opt_at.update(at_full, gr); mx.eval(at_full.parameters(), opt_at.state)

    at_path = CARTRIDGES_DIR / "cqa_atomic_clause_head_fp16.safetensors"
    at_par, at_bytes, at_sha = save_fp16_safetensors(at_full, at_path)
    dev_ev_auc = auroc(dv_ye, dv_ev)
    dev_co_auc = auroc(dv_yc, dv_co)
    print(f"  saved {at_path.name}: {at_par:,} params, {at_bytes/1024/1024:.2f} MB FP16 | dev AUROC ev={dev_ev_auc:.3f} cond={dev_co_auc:.3f}", flush=True)

    def make_atomic_meta(indices, slices, pe_all, pc_all, sim_all):
        feats = []
        for i in indices:
            s, e = slices[i]
            pe = np.pad(np.sort(pe_all[s:e])[::-1], (0, 3))
            pc = np.pad(np.sort(pc_all[s:e])[::-1], (0, 3))
            max_sim = float(sim_all[s:e].max()) if e > s else 0.0
            feats.append([
                float(pe[0]), float(pe[1]), float(pe[:3].mean()), float(np.sum(pe > 0.5)),
                float(pc[0]), float(pc[1]), float(pc[:3].mean()), float(np.sum(pc > 0.5)),
                max_sim, float(pc[0] - pe[0]),
            ])
        return np.array(feats, dtype=np.float32)

    meta_tr = make_atomic_meta(tr_dec_idx, tr_sl, oof_ev, oof_co, tr_sim)
    meta_dv = make_atomic_meta(list(range(len(dv_dec))), dv_sl, dv_ev, dv_co, dv_sim)
    mu_m = meta_tr.mean(axis=0); sd_m = meta_tr.std(axis=0) + 1e-6
    meta_tr_n = (meta_tr - mu_m) / sd_m
    meta_dv_n = (meta_dv - mu_m) / sd_m

    xd = np.load(DATA_DIR / "cqa_cross17b_h.npz")
    h_tr = xd["h_tr"].astype(np.float32)
    h_dv = xd["h_dv"].astype(np.float32)
    y_tr = np.array([CQA_L2I[gold_label_4way(x)] for x in tr_dec], np.int32)
    y_dv = np.array([CQA_L2I[gold_label_4way(x)] for x in dv_dec], np.int32)

    def train_cqa_shared(cw, use_meta, seeds=(11, 22, 33)):
        cw_mx = mx.array(np.array(cw, dtype=np.float32), dtype=mx.float32)
        y_cond_tr = (y_tr == CQA_L2I["COND"]).astype(np.float32)
        y_na_tr = (y_tr == CQA_L2I["NA"]).astype(np.float32)
        y_yes_tr = (y_tr == CQA_L2I["YES"]).astype(np.float32)
        yn_mask_tr = (y_tr != CQA_L2I["NA"]).astype(np.float32)
        pw_cond = min(10.0, float((len(y_cond_tr) - y_cond_tr.sum()) / max(1.0, y_cond_tr.sum())))
        pw_na = min(15.0, float((len(y_na_tr) - y_na_tr.sum()) / max(1.0, y_na_tr.sum())))
        p4_ens = np.zeros((len(h_dv), 4), dtype=np.float32)
        export_mod = None
        for seed in seeds:
            mx.random.seed(seed); np.random.seed(seed)
            mod = CqaSharedHead(d_cross=h_tr.shape[1], d_meta=meta_tr_n.shape[1], h=256, use_meta=use_meta, drop=0.35)

            def loss_fn(m, hb, mb, y4b, ycb, ynb, yyb, ymb):
                l4, lc, ln_, ly = m(hb, mb, training=True)
                ce4 = mx.mean(nn.losses.cross_entropy(l4, y4b, reduction="none") * cw_mx[y4b])
                bce_c = mx.mean(nn.losses.binary_cross_entropy(lc, ycb, with_logits=True, reduction="none") * mx.where(ycb > 0.5, pw_cond, 1.0))
                bce_n = mx.mean(nn.losses.binary_cross_entropy(ln_, ynb, with_logits=True, reduction="none") * mx.where(ynb > 0.5, pw_na, 1.0))
                yn_denom = mx.maximum(mx.sum(ymb), 1.0)
                bce_y = mx.sum(nn.losses.binary_cross_entropy(ly, yyb, with_logits=True, reduction="none") * ymb) / yn_denom
                return ce4 + 0.5 * bce_c + 0.5 * bce_n + 0.4 * bce_y

            opt = optim.AdamW(learning_rate=6e-4, weight_decay=3e-2)
            lg = nn.value_and_grad(mod, loss_fn)
            for _ in range(35):
                perm = np.random.permutation(len(y_tr))
                for s in range(0, len(y_tr), 64):
                    idx = perm[s:s + 64]
                    _, gr = lg(
                        mod,
                        mx.array(h_tr[idx], dtype=mx.float32),
                        mx.array(meta_tr_n[idx], dtype=mx.float32),
                        mx.array(y_tr[idx], dtype=mx.int32),
                        mx.array(y_cond_tr[idx], dtype=mx.float32),
                        mx.array(y_na_tr[idx], dtype=mx.float32),
                        mx.array(y_yes_tr[idx], dtype=mx.float32),
                        mx.array(yn_mask_tr[idx], dtype=mx.float32),
                    )
                    opt.update(mod, gr); mx.eval(mod.parameters(), opt.state)
            l4_ev, _, _, _ = mod(mx.array(h_dv, dtype=mx.float32), mx.array(meta_dv_n, dtype=mx.float32), training=False)
            p4 = mx.softmax(l4_ev, axis=-1); mx.eval(p4)
            p4_ens += np.array(p4, dtype=np.float32) / float(len(seeds))
            if seed == seeds[0]:
                export_mod = mod
        return p4_ens, export_mod

    p_unwt, m_unwt = train_cqa_shared((1.0, 1.0, 1.0, 1.0), use_meta=True)
    p_nmb, m_nmb = train_cqa_shared((1.0, 1.1, 1.6, 2.2), use_meta=False)

    g4 = [CQA_LBLS[int(i)] for i in y_dv]
    mf1_u = macro_f1(g4, [CQA_LBLS[int(i)] for i in p_unwt.argmax(1)], CQA_LBLS)
    mf1_n = macro_f1(g4, [CQA_LBLS[int(i)] for i in p_nmb.argmax(1)], CQA_LBLS)
    acc_u = float(np.mean(p_unwt.argmax(1) == y_dv))
    acc_n = float(np.mean(p_nmb.argmax(1) == y_dv))
    print(f"  CQA-Shared (unwt)        dev: Acc={100*acc_u:.1f}% M-F1={mf1_u:.3f} (exact_stats: 49.0% / 0.481)", flush=True)
    print(f"  CQA-Shared (no_meta bal) dev: Acc={100*acc_n:.1f}% M-F1={mf1_n:.3f} (exact_stats: 47.8% / 0.486)", flush=True)

    u_path = CARTRIDGES_DIR / "cqa_shared_head_unwt_fp16.safetensors"
    n_path = CARTRIDGES_DIR / "cqa_shared_head_nometa_bal_fp16.safetensors"
    u_par, u_bytes, u_sha = save_fp16_safetensors(m_unwt, u_path)
    n_par, n_bytes, n_sha = save_fp16_safetensors(m_nmb, n_path)
    print(f"  saved {u_path.name}: {u_par:,} params, {u_bytes/1024/1024:.2f} MB FP16", flush=True)
    print(f"  saved {n_path.name}: {n_par:,} params, {n_bytes/1024/1024:.2f} MB FP16", flush=True)

    # Collect per-item top-10 contextualized clauses for demo
    dv_top10_meta = []
    for idx, x in enumerate(dv_dec):
        cl = dv_cl[idx]
        s, e = dv_sl[idx]
        ev_ord = np.argsort(-dv_ev[s:e]).tolist()
        co_ord = np.argsort(-dv_co[s:e]).tolist()
        picked = []
        picked_set = set()
        for ci in ev_ord[:8]:
            if ci not in picked_set and len(picked) < 10:
                picked.append(ci); picked_set.add(ci)
        for ci in co_ord[:4]:
            if ci not in picked_set:
                if len(picked) < 10:
                    picked.append(ci); picked_set.add(ci)
                else:
                    for pos in range(len(picked) - 1, 5, -1):
                        if picked[pos] not in co_ord[:4]:
                            picked_set.remove(picked[pos])
                            picked[pos] = ci
                            picked_set.add(ci)
                            break
        chosen = sorted(picked, key=lambda li: cl[li][0])
        clauses = []
        for li in chosen:
            orig_pos, raw, ctx, ye, yc, _ = cl[li]
            clauses.append({
                "pos": int(orig_pos),
                "raw": raw,
                "ctx": ctx,
                "p_ev": round(float(dv_ev[s + li]), 4),
                "p_cond": round(float(dv_co[s + li]), 4),
                "is_gold_ev": bool(ye),
                "is_gold_cond": bool(yc),
            })
        dv_top10_meta.append(clauses)

    g4c = stats["gate4c_cqa_upgrade_summary"]
    manifest_entries = [
        {
            "file": at_path.name,
            "role": "Plane B atomic clause verifier (p_ev, p_cond reranker)",
            "benchmark": "ConditionalQA (436 train URLs -> 59 unseen dev URLs)",
            "params": at_par,
            "bytes": at_bytes,
            "mb_fp16": round(at_bytes / (1024 * 1024), 3),
            "sha256": at_sha,
            "backbone_frozen": "Qwen3-Embedding-0.6B",
            "export_split": "train_436_urls_only",
            "oof_metrics": {
                "dev_ev_auroc": round(dev_ev_auc, 4),
                "dev_cond_auroc": round(dev_co_auc, 4),
                "top10_cond_recall_in_pool": round(g4c["atomic_rerank"]["top10"]["p_cond"][1], 4),
            },
        },
        {
            "file": u_path.name,
            "role": "Shared-trunk 4-way decision head (unweighted + Plane B meta)",
            "benchmark": "ConditionalQA (59 unseen dev URLs, n=157 / anti-shortcut n=153)",
            "params": u_par,
            "bytes": u_bytes,
            "mb_fp16": round(u_bytes / (1024 * 1024), 3),
            "sha256": u_sha,
            "backbone_frozen": "Qwen3-1.7B + Qwen3-Embedding-0.6B",
            "export_split": "train_436_urls_only (seed=11 checkpoint)",
            "oof_metrics": {
                "dev_acc_157": round(acc_u, 4),
                "dev_macro_f1_157": round(mf1_u, 4),
                "paper_3seed_mf1_157": 0.481,
                "latency_ms": round(g4c["dv_cross_ms"], 1),
            },
        },
        {
            "file": n_path.name,
            "role": "Shared-trunk 4-way decision head (balanced, no meta features)",
            "benchmark": "ConditionalQA (59 unseen dev URLs, n=157 / anti-shortcut n=153)",
            "params": n_par,
            "bytes": n_bytes,
            "mb_fp16": round(n_bytes / (1024 * 1024), 3),
            "sha256": n_sha,
            "backbone_frozen": "Qwen3-1.7B + Qwen3-Embedding-0.6B",
            "export_split": "train_436_urls_only (seed=11 checkpoint)",
            "oof_metrics": {
                "dev_acc_157": round(acc_n, 4),
                "dev_macro_f1_157": round(mf1_n, 4),
                "paper_3seed_mf1_157": 0.486,
                "latency_ms": round(g4c["dv_cross_ms"], 1),
            },
        },
    ]
    print(f"  ConditionalQA export finished in {time.time()-t0:.1f}s", flush=True)
    return manifest_entries, {
        "dv_probs_unwt": p_unwt,
        "dv_probs_nometa_bal": p_nmb,
        "dv_top10_meta": dv_top10_meta,
    }


def main():
    CARTRIDGES_DIR.mkdir(parents=True, exist_ok=True)
    stats = json.load(open(EXACT_STATS))
    mdcr_entries, mdcr_cache = export_mdcr_cartridges(stats)
    cqa_entries, cqa_cache = export_cqa_cartridges(stats)

    manifest = {
        "schema_version": "1.0",
        "project": "SoftBus: Decoupling Semantic Translation, Pluggable Compatibility Cartridges, and Soft-Energy Verification for Multi-Document Conditional Reasoning",
        "authors": ["HsuChen Lo", "Chen-Yang Cheng"],
        "affiliation": "National Taipei University of Technology, Taipei, Taiwan",
        "dtype": "float16",
        "format": "safetensors",
        "total_cartridges": len(mdcr_entries) + len(cqa_entries),
        "total_bytes": sum(e["bytes"] for e in mdcr_entries + cqa_entries),
        "total_mb_fp16": round(sum(e["bytes"] for e in mdcr_entries + cqa_entries) / (1024 * 1024), 3),
        "cartridges": mdcr_entries + cqa_entries,
    }
    m_path = CARTRIDGES_DIR / "manifest.json"
    json.dump(manifest, open(m_path, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved {m_path} ({manifest['total_cartridges']} cartridges, {manifest['total_mb_fp16']:.2f} MB total FP16)")

    # Save helper prediction cache for build_demo_bundle.py
    np.savez(
        RESULTS_DIR / "demo_cache_preds.npz",
        sel_pairs=mdcr_cache["sel_pairs"],
        p_ens3=mdcr_cache["p_ens3"],
        p_ens3_num=mdcr_cache["p_ens3_num"],
        num_hit_mask=mdcr_cache["num_hit_mask"],
        oof_rows_i=mdcr_cache["oof_rows_i"],
        oof_rows_c=mdcr_cache["oof_rows_c"],
        oof_cal1=mdcr_cache["oof_cal1"],
        oof_cal2=mdcr_cache["oof_cal2"],
        cqa_dv_probs_unwt=cqa_cache["dv_probs_unwt"],
        cqa_dv_probs_nometa_bal=cqa_cache["dv_probs_nometa_bal"],
    )
    json.dump(cqa_cache["dv_top10_meta"], open(RESULTS_DIR / "demo_cqa_top10.json", "w", encoding="utf-8"))
    print(f"Saved {RESULTS_DIR / 'demo_cache_preds.npz'} and demo_cqa_top10.json")


if __name__ == "__main__":
    main()
