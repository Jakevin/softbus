"""Gate 7A: Protocol alignment (Table 2 n=10), parameter/view-matched controls & n=60 McNemar (Table 3),
ConditionalQA end-to-end latency breakdown, and scaling beyond 20 documents
(real MDCR sparse Bi-Enc prefilter Pareto sweep, N=20..500 offline compile curve, m=2..8 B&B curve).
"""

from __future__ import annotations

import gc
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm import generate, load as lm_load
from mlx_lm.sample_utils import make_sampler

ROOT = Path("/Volumes/1Tb/projects/durit-cartridge-verifier")
sys.path.insert(0, str(ROOT / "scripts"))

from exp_gate0_e2e import macro_f1, parse_json_obj
from exp_gate1_plane_b_cross_ft import rel_f1
from exp_gate3a_cqa_atomic import AtomicClauseHead
from exp_gate3b_mdcr_full517 import bootstrap_ci, exact_mcnemar_p
from exp_gate6c_baselines import MDCR_SYS, SYMB_SYS, rels_from_probs
from exp_plane_b_verifier import EnergyRelationHead, L2I as REL_L2I, doc_of, mlx_flatten_params
from exp_soft_energy_diag import eval_ast, rel_violation_energy, soft_solve_question
from mdcr_eval_core import load_mdcr

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CART_DIR = ROOT / "cartridges"
QWEN17B = "/Volumes/1Tb/models/Qwen3-1.7B"
EMB_MODEL = "/Volumes/1Tb/models/Qwen3-Embedding-0.6B"
OUT_PATH = RESULTS_DIR / "gate7a_parity_scaling_summary.json"


# ---------------------------------------------------------------------------
# Part 1: Table 2 n=10 Nested-CV alignment
# ---------------------------------------------------------------------------

def part1_table2_n10_nested(gold_rows):
    print("=== Part 1: Table 2 n=10 Nested-CV Alignment ===", flush=True)
    g2c = json.load(open(RESULTS_DIR / "gate2c_27b_think_fixed_n10.json"))
    g6a = json.load(open(RESULTS_DIR / "gate6a_nested_cv_summary.json"))
    t_pos = g2c["t_pos"]
    t_idxs = g2c["t_idxs"]
    golds10 = [(gold_rows[i]["q0"], gold_rows[i]["q1"], gold_rows[i]["q2"]) for i in t_idxs]

    out = {"t_pos": t_pos, "t_idxs": t_idxs, "models": {}}
    for key in [
        "old0d_raw_nested_single_tau",
        "old0d_raw_nested_dual_tau",
        "old0d_cal_nested_single_tau",
        "old0d_cal_nested_dual_tau",
        "old0d_v3_cal_nested_single_tau",
        "old0d_v3_cal_nested_dual_tau",
        "old0d_raw_oracle_rels_nested",
    ]:
        preds60 = g6a["n60"][key]["preds"]
        preds10 = [tuple(preds60[p]) for p in t_pos]
        q0 = sum(int(p[0] == g[0]) for p, g in zip(preds10, golds10))
        q1 = sum(int(p[1] == g[1]) for p, g in zip(preds10, golds10))
        q2 = sum(int(p[2] == g[2]) for p, g in zip(preds10, golds10))
        all3 = sum(int(p == g) for p, g in zip(preds10, golds10))
        out["models"][key] = {"q0": q0, "q1": q1, "q2": q2, "all3": all3, "n": 10}
        print(f"  {key:32s} | q0={q0}/10 q1={q1}/10 q2={q2}/10 | all3={all3}/10", flush=True)
    return out


# ---------------------------------------------------------------------------
# Part 2: Parameter/View-Matched Controls on MDCR n=517 + n=60 McNemar
# ---------------------------------------------------------------------------

class ParamMatchedBiMLP(nn.Module):
    """~887K-param MLP using ONLY Bi-Enc 0.6B embeddings [u, v, |u-v|, u*v, u-v] (no Cross-1.7B, no numeric)."""
    def __init__(self, d=1024, h=156, hid2=192, drop=0.35):
        super().__init__()
        self.proj = nn.Linear(d, h)
        self.ln = nn.LayerNorm(h)
        # 5*h=780 -> 780*192 + 1024*156 = ~310K; use direct concat MLP on 5*d? Better: d->320 then 5*320->280!
        # Let's compute exact params in constructor with configurable h1/h2.
        self.fc1 = nn.Linear(5 * h, hid2)
        self.fc2 = nn.Linear(hid2, 5)
        self.drop = nn.Dropout(drop)

    def __call__(self, u, v, training=False):
        zu = self.ln(nn.gelu(self.proj(u)))
        zv = self.ln(nn.gelu(self.proj(v)))
        feat = mx.concatenate([zu, zv, mx.abs(zu - zv), zu * zv, zu - zv], axis=-1)
        if training:
            feat = self.drop(feat)
        hid = nn.gelu(self.fc1(feat))
        if training:
            hid = self.drop(hid)
        return self.fc2(hid)


class ParamMatchedConcatDualMLP(nn.Module):
    """~887K-param plain Concat-MLP on EXACT same Dual-View inputs [h_ab, h_ba, u, v] (6144-d? -> no, symmetric h_avg + u + v = 4096-d),
    NO symmetric bi-encoder interaction features [|zu-zv|, zu*zv, zu-zv], NO numeric tool."""
    def __init__(self, in_dim=4096, h1=212, h2=80, drop=0.35):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, h1)
        self.ln = nn.LayerNorm(h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 5)
        self.drop = nn.Dropout(drop)

    def __call__(self, x, training=False):
        z = nn.gelu(self.ln(self.fc1(x)))
        if training:
            z = self.drop(z)
        z = nn.gelu(self.fc2(z))
        if training:
            z = self.drop(z)
        return self.fc3(z)


class LinearRelHead(nn.Module):
    def __init__(self, in_dim, n_cls=5):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_cls)

    def __call__(self, x):
        return self.fc(x)


def train_rel_fold(model, X_tr, y_tr, X_va, epochs=45, lr=1e-3, wd=2e-2, bs=256, seed=42, pair_mode=False):
    mx.random.seed(seed)
    np.random.seed(seed)
    cnts = np.bincount(y_tr, minlength=5).astype(np.float32)
    w = np.sqrt(cnts.sum() / np.maximum(cnts, 1.0))
    w = np.minimum(w / w.mean(), 4.0)
    w_mx = mx.array(w, dtype=mx.float32)
    opt = optim.AdamW(learning_rate=lr, weight_decay=wd)

    if pair_mode:
        u_tr, v_tr = X_tr
        u_va, v_va = X_va
        def loss_fn(m, ub, vb, yb):
            return mx.mean(nn.losses.cross_entropy(m(ub, vb, training=True), yb, reduction="none") * w_mx[yb])
        lg = nn.value_and_grad(model, loss_fn)
        N = len(y_tr)
        for _ in range(epochs):
            perm = np.random.permutation(N)
            for s in range(0, N, bs):
                idx = perm[s:s + bs]
                _, gr = lg(model, mx.array(u_tr[idx]), mx.array(v_tr[idx]), mx.array(y_tr[idx]))
                opt.update(model, gr)
                mx.eval(model.parameters(), opt.state)
        ps = []
        for s in range(0, len(u_va), 512):
            p = mx.softmax(model(mx.array(u_va[s:s+512]), mx.array(v_va[s:s+512]), training=False), axis=-1)
            mx.eval(p)
            ps.append(np.array(p, np.float32))
        return np.concatenate(ps, axis=0)
    else:
        def loss_fn(m, xb, yb):
            return mx.mean(nn.losses.cross_entropy(m(xb, training=True) if hasattr(m, "drop") else m(xb), yb, reduction="none") * w_mx[yb])
        lg = nn.value_and_grad(model, loss_fn)
        N = len(y_tr)
        for _ in range(epochs):
            perm = np.random.permutation(N)
            for s in range(0, N, bs):
                idx = perm[s:s + bs]
                _, gr = lg(model, mx.array(X_tr[idx]), mx.array(y_tr[idx]))
                opt.update(model, gr)
                mx.eval(model.parameters(), opt.state)
        ps = []
        for s in range(0, len(X_va), 512):
            xb = mx.array(X_va[s:s+512])
            out = model(xb, training=False) if hasattr(model, "drop") else model(xb)
            p = mx.softmax(out, axis=-1)
            mx.eval(p)
            ps.append(np.array(p, np.float32))
        return np.concatenate(ps, axis=0)


def part2_param_matched_and_mcnemar(docs, parsed, qs, cond_texts, doc_conds, pair_label, gold_rows):
    print("\n=== Part 2A: Parameter-Matched & View-Matched Controls (MDCR n=517, 4-fold doc-OOF) ===", flush=True)
    golds = [(r["q0"], r["q1"], r["q2"]) for r in gold_rows]
    cond_ids = sorted(cond_texts.keys(), key=lambda c: (doc_of(c), int(c.split("-")[1][1:])))
    c2i = {c: i for i, c in enumerate(cond_ids)}
    embs = np.load(DATA_DIR / "mdcr_cond_embs.npz", allow_pickle=True)["embs"].astype(np.float32)
    cf = np.load(DATA_DIR / "mdcr_cross17b_h_full517.npz", allow_pickle=True)
    sel_pairs = [tuple(p) for p in cf["pairs"]]
    h_ab = cf["h_ab"].astype(np.float32)
    h_ba = cf["h_ba"].astype(np.float32)
    y_sel = np.array([
        REL_L2I["none" if pair_label.get((a, b), "none") in ("choose one", "potentially conflicting") else pair_label.get((a, b), "none")]
        for a, b in sel_pairs
    ], dtype=np.int32)
    u_sel = np.stack([embs[c2i[a]] for a, _ in sel_pairs])
    v_sel = np.stack([embs[c2i[b]] for _, b in sel_pairs])
    da_sel = np.array([doc_of(a) for a, _ in sel_pairs])
    db_sel = np.array([doc_of(b) for _, b in sel_pairs])

    rng = np.random.default_rng(2026)
    doc_perm = rng.permutation(20)
    folds = [set(int(x) for x in doc_perm[k * 5:(k + 1) * 5]) for k in range(4)]
    inv_map = np.array([0, 1, 2, 4, 3], dtype=np.int32)

    dc = np.load(RESULTS_DIR / "demo_cache_preds.npz", allow_pickle=True)
    soft_cal1 = [{} for _ in range(len(qs))]
    for ri, rc, pv in zip(dc["oof_rows_i"], dc["oof_rows_c"], dc["oof_cal1"]):
        soft_cal1[int(ri)][str(rc)] = pv

    # Exact Ens3Way+Num OOF reference predictions (same as Table 3!)
    p_ens3n = dc["p_ens3_num"]
    w_ens3n = rels_from_probs(sel_pairs, p_ens3n, tau=0.55)
    ref_preds = [soft_solve_question(parsed, qs[i]["doc_idxs"], soft_cal1[i], w_ens3n, lam_rel=1.0, energy_thresh=0.45) for i in range(len(qs))]
    ref_q0 = [p[0] == g[0] for p, g in zip(ref_preds, golds)]
    ref_q1 = [p[1] == g[1] for p, g in zip(ref_preds, golds)]
    ref_q2 = [p[2] == g[2] for p, g in zip(ref_preds, golds)]

    def eval_probs(probs, name, n_params):
        mf1, det = rel_f1(y_sel, probs.argmax(1), [1, 2, 3, 4])
        w_rels = rels_from_probs(sel_pairs, probs, tau=0.55)
        preds = [soft_solve_question(parsed, qs[i]["doc_idxs"], soft_cal1[i], w_rels, lam_rel=1.0, energy_thresh=0.45) for i in range(len(qs))]
        y0g, y1g, y2g = zip(*golds)
        y0p, y1p, y2p = zip(*preds)
        c0 = [a == b for a, b in zip(y0g, y0p)]
        c1 = [a == b for a, b in zip(y1g, y1p)]
        c2 = [a == b for a, b in zip(y2g, y2p)]
        p0, w0, l0 = exact_mcnemar_p(ref_q0, c0)
        p1, w1, l1 = exact_mcnemar_p(ref_q1, c1)
        p2, w2, l2 = exact_mcnemar_p(ref_q2, c2)
        row = {
            "params": int(n_params),
            "rel_macro_f1": float(mf1),
            "conflict_f1": float(det[1][0]),
            "eq_f1": float(det[2][0]),
            "incl_f1": float(0.5 * (det[3][0] + det[4][0])),
            "q0_acc": float(np.mean(c0)), "q0_mf1": macro_f1(y0g, y0p, [False, True]),
            "q1_acc": float(np.mean(c1)), "q1_mf1": macro_f1(y1g, y1p, [False, True]),
            "q2_acc": float(np.mean(c2)), "q2_mf1": macro_f1(y2g, y2p, [0, 1, 2, 3]),
            "mcnemar_vs_ens3n": {
                "q0": {"w": w0, "l": l0, "p": float(p0)},
                "q1": {"w": w1, "l": l1, "p": float(p1)},
                "q2": {"w": w2, "l": l2, "p": float(p2)},
            },
        }
        print(f"  {name:30s} ({n_params/1e3:5.1f}K) | rel={mf1:.3f} C={det[1][0]:.3f} | q1={100*row['q1_acc']:5.1f}% ({row['q1_mf1']:.3f}) | q2={100*row['q2_acc']:5.1f}% ({row['q2_mf1']:.3f}) | p={p1:.3g}/{p2:.3g}", flush=True)
        return row

    # Exact symmetric dual-view concat input: mean of [h_ab, u, v] and [h_ba, v, u] via swapped aug!
    X_dual_ab = np.concatenate([h_ab, u_sel, v_sel], axis=1)
    X_dual_ba = np.concatenate([h_ba, v_sel, u_sel], axis=1)

    oof_bi_mlp = np.zeros((len(sel_pairs), 5), dtype=np.float32)
    oof_cat_dual = np.zeros((len(sel_pairs), 5), dtype=np.float32)
    oof_lr_dual = np.zeros((len(sel_pairs), 5), dtype=np.float32)
    p_bi_mlp = p_cat_dual = p_lr_dual = 0

    for k, held in enumerate(folds):
        va = np.array([(da_sel[i] in held or db_sel[i] in held) for i in range(len(sel_pairs))])
        tr = np.array([(da_sel[i] not in held and db_sel[i] not in held) for i in range(len(sel_pairs))])
        y_aug = np.concatenate([y_sel[tr], inv_map[y_sel[tr]]], axis=0)

        # 1. Param-matched 0.6B-only MLP (~887K: d=1024, h=320 -> 328K + 5*320=1600 -> 346 = 554K => ~885K!)
        m_bi = ParamMatchedBiMLP(d=1024, h=320, hid2=346, drop=0.35)
        p_bi_mlp = sum(p.size for p in mlx_flatten_params(m_bi.parameters()))
        u_aug = np.concatenate([u_sel[tr], v_sel[tr]], axis=0)
        v_aug = np.concatenate([v_sel[tr], u_sel[tr]], axis=0)
        p_ab = train_rel_fold(m_bi, (u_aug, v_aug), y_aug, (u_sel[va], v_sel[va]), epochs=50, lr=1e-3, wd=2e-2, seed=42 + k, pair_mode=True)
        # Re-eval swapped for symmetric inference
        p_ba = []
        for s in range(0, int(va.sum()), 512):
            q = mx.softmax(m_bi(mx.array(v_sel[va][s:s+512]), mx.array(u_sel[va][s:s+512]), training=False), axis=-1)
            mx.eval(q); p_ba.append(np.array(q, np.float32))
        oof_bi_mlp[va] = 0.5 * (p_ab + np.concatenate(p_ba, axis=0)[:, inv_map])

        # 2. Param+View-matched plain Concat-MLP Dual-View (~887K: 4096->212->80->5, NO bi-enc interaction, NO numeric tool)
        X_aug = np.concatenate([X_dual_ab[tr], X_dual_ba[tr]], axis=0)
        m_cd = ParamMatchedConcatDualMLP(in_dim=4096, h1=212, h2=80, drop=0.35)
        p_cat_dual = sum(p.size for p in mlx_flatten_params(m_cd.parameters()))
        p_ab = train_rel_fold(m_cd, X_aug, y_aug, X_dual_ab[va], epochs=50, lr=7e-4, wd=3e-2, seed=100 + k, pair_mode=False)
        p_ba = []
        for s in range(0, int(va.sum()), 512):
            q = mx.softmax(m_cd(mx.array(X_dual_ba[va][s:s+512]), training=False), axis=-1)
            mx.eval(q); p_ba.append(np.array(q, np.float32))
        oof_cat_dual[va] = 0.5 * (p_ab + np.concatenate(p_ba, axis=0)[:, inv_map])

        # 3. Linear LogReg Dual-View (20.5K params on exact same 4096-d inputs)
        m_lr = LinearRelHead(in_dim=4096, n_cls=5)
        p_lr_dual = sum(p.size for p in mlx_flatten_params(m_lr.parameters()))
        p_ab = train_rel_fold(m_lr, X_aug, y_aug, X_dual_ab[va], epochs=45, lr=1e-2, wd=1e-2, seed=200 + k, pair_mode=False)
        p_ba = []
        for s in range(0, int(va.sum()), 512):
            q = mx.softmax(m_lr(mx.array(X_dual_ba[va][s:s+512])), axis=-1)
            mx.eval(q); p_ba.append(np.array(q, np.float32))
        oof_lr_dual[va] = 0.5 * (p_ab + np.concatenate(p_ba, axis=0)[:, inv_map])

    controls = {
        "mlp_06b_matched": eval_probs(oof_bi_mlp, "MLP-0.6B (param-matched)", p_bi_mlp),
        "concat_mlp_dualview_matched": eval_probs(oof_cat_dual, "Concat-MLP DualView (matched)", p_cat_dual),
        "logreg_dualview": eval_probs(oof_lr_dual, "LogReg DualView (20.5K)", p_lr_dual),
    }

    # --- Part 2B: Exact n=60 McNemar vs SymbCoT 1.7B & saved LoRA 1.7B OOF ---
    print("\n=== Part 2B: Exact n=60 McNemar vs SymbCoT & Saved LoRA 1.7B OOF ===", flush=True)
    idxs60 = json.load(open(RESULTS_DIR / "gate0b_e2e_qwen17b.json"))["idxs"]
    golds60 = [(gold_rows[i]["q0"], gold_rows[i]["q1"], gold_rows[i]["q2"]) for i in idxs60]
    g6a = json.load(open(RESULTS_DIR / "gate6a_nested_cv_summary.json"))
    sb_n2 = [tuple(p) for p in g6a["n60"]["old0d_cal_nested_dual_tau"]["preds"]]

    # SymbCoT greedy eval (no training)
    lm, tok = lm_load(QWEN17B)
    sampler = make_sampler(temp=0.0)
    symb_preds = []
    symb_valid = 0
    for qi in idxs60:
        q = qs[qi]
        doc_blk = "\n\n".join(
            f"Scholarship {di} ({docs[di]['title']}):\n" + "\n".join(f"  - {c}: {cond_texts[c]}" for c in doc_conds[di])
            for di in q["doc_idxs"]
        )
        usr = f"Profile: {q['scenario']}\n\n{doc_blk}\n\nSolve Step 1 -> Step 2 -> Step 3 JSON."
        msgs = [{"role": "system", "content": SYMB_SYS}, {"role": "user", "content": usr}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        resp = generate(lm, tok, prompt=prompt, max_tokens=1024, sampler=sampler, verbose=False)
        obj = parse_json_obj(resp)
        if obj and all(k in obj for k in ("q0", "q1", "q2")):
            try:
                symb_preds.append((bool(obj["q0"]), bool(obj["q1"]), int(obj["q2"])))
                symb_valid += 1
            except Exception:
                symb_preds.append((None, None, None))
        else:
            symb_preds.append((None, None, None))
    del lm, tok; mx.clear_cache(); gc.collect()

    # Saved LoRA 1.7B OOF adapters (ZERO retraining!)
    fold_of_doc = {d: fk for fk, fh in enumerate(folds) for d in fh}
    def fmt_usr(qi):
        q = qs[qi]
        doc_blk = "\n".join(
            f"Doc {di} ({docs[di]['title']}): " + " | ".join(cond_texts[c] for c in doc_conds[di])
            for di in q["doc_idxs"]
        )[:4200]
        return f"Profile: {q['scenario']}\n\nScholarships:\n{doc_blk}\n\nJSON:"

    lora_preds = [None] * len(idxs60)
    lora_valid = 0
    for k in range(4):
        va_pos = [p for p, qi in enumerate(idxs60) if min(fold_of_doc[d] for d in qs[qi]["doc_idxs"]) == k]
        if not va_pos:
            continue
        ad = RESULTS_DIR / f"lora_mdcr_f{k}"
        lm, tok = lm_load(QWEN17B, adapter_path=str(ad))
        sampler = make_sampler(temp=0.0)
        for p in va_pos:
            qi = idxs60[p]
            msgs = [{"role": "system", "content": MDCR_SYS}, {"role": "user", "content": fmt_usr(qi)}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            resp = generate(lm, tok, prompt=prompt, max_tokens=48, sampler=sampler, verbose=False)
            obj = parse_json_obj(resp)
            if obj and all(x in obj for x in ("q0", "q1", "q2")):
                try:
                    lora_preds[p] = (bool(obj["q0"]), bool(obj["q1"]), int(obj["q2"]))
                    lora_valid += 1
                except Exception:
                    lora_preds[p] = (None, None, None)
            else:
                lora_preds[p] = (None, None, None)
        del lm, tok; mx.clear_cache(); gc.collect()

    def mc_vs_sb(other, label):
        res = {}
        for qi_idx, qname in enumerate(["q0", "q1", "q2"]):
            sb_c = [p[qi_idx] == g[qi_idx] for p, g in zip(sb_n2, golds60)]
            ot_c = [p[qi_idx] == g[qi_idx] for p, g in zip(other, golds60)]
            pv, w, l = exact_mcnemar_p(sb_c, ot_c)
            res[qname] = {"w": w, "l": l, "p": float(pv), "acc": float(np.mean(ot_c))}
        print(f"  Nested 2-tau vs {label:12s} | q0={res['q0']['w']}W/{res['q0']['l']}L (p={res['q0']['p']:.3g}) | q1={res['q1']['w']}W/{res['q1']['l']}L (p={res['q1']['p']:.3g}) | q2={res['q2']['w']}W/{res['q2']['l']}L (p={res['q2']['p']:.3g})", flush=True)
        return res

    mcnemar_n60 = {
        "symbcot_valid": symb_valid,
        "lora_valid": lora_valid,
        "nested2tau_vs_symbcot": mc_vs_sb(symb_preds, "SymbCoT"),
        "nested2tau_vs_lora": mc_vs_sb(lora_preds, "LoRA 1.7B"),
    }
    return {"param_view_matched_n517": controls, "mcnemar_n60": mcnemar_n60}


# ---------------------------------------------------------------------------
# Part 3: ConditionalQA End-to-End Query Latency Breakdown
# ---------------------------------------------------------------------------

def part3_cqa_latency():
    print("\n=== Part 3: ConditionalQA End-to-End Online Latency Breakdown ===", flush=True)
    g4c = json.load(open(RESULTS_DIR / "gate4c_cqa_upgrade_summary.json"))
    cross_ms = float(g4c["dv_cross_ms"])
    direct_ms = float(g4c["direct_ms"])

    dev = json.load(open(DATA_DIR / "conditionalqa" / "dev.json"))
    from exp_gate4c_cqa_upgrade import is_decision
    dv_dec = [x for x in dev if is_decision(x)]
    queries = [f"{x['scenario']} {x['question']}" for x in dv_dec]

    from mlx_lm.models.qwen3 import Model as Qwen3Model, ModelArgs as Qwen3Args
    from transformers import AutoTokenizer
    cfg = json.load(open(Path(EMB_MODEL) / "config.json"))
    wrapper = Qwen3Model(Qwen3Args.from_dict(cfg))
    emb_bb = wrapper.model
    emb_bb.load_weights(list(mx.load(str(Path(EMB_MODEL) / "model.safetensors")).items()), strict=True)
    emb_tok = AutoTokenizer.from_pretrained(EMB_MODEL)
    # Warmup 5 queries
    for q in queries[:5]:
        ids = mx.array([emb_tok.encode(q)[:256]], dtype=mx.int32)
        h = emb_bb(ids)[:, -1, :]
        mx.eval(h)
    t0 = time.time()
    q_embs = []
    for q in queries:
        ids = mx.array([emb_tok.encode(q)[:256]], dtype=mx.int32)
        h = emb_bb(ids)[:, -1, :].astype(mx.float32)
        h = h / (mx.sqrt(mx.sum(h * h, axis=-1, keepdims=True)) + 1e-8)
        mx.eval(h)
        q_embs.append(np.array(h[0], dtype=np.float32))
    q_enc_ms = 1000.0 * (time.time() - t0) / len(queries)
    del wrapper, emb_bb, emb_tok; mx.clear_cache(); gc.collect()

    # AtomicClauseHead Top-24 rerank time per query (single query x 24 clauses)
    at = AtomicClauseHead(d=1024, h=192)
    at.load_weights(list(mx.load(str(CART_DIR / "cqa_atomic_clause_head_fp16.safetensors")).items()))
    at.set_dtype(mx.float32)
    dummy_c = mx.array(np.random.randn(24, 1024).astype(np.float32))
    q_arr = np.stack(q_embs, axis=0)
    # Warmup
    for _ in range(5):
        le, lc = at(mx.broadcast_to(mx.array(q_arr[0:1]), (24, 1024)), dummy_c)
        mx.eval(le, lc)
    t1 = time.time()
    for i in range(len(queries)):
        qb = mx.broadcast_to(mx.array(q_arr[i:i+1]), (24, 1024))
        le, lc = at(qb, dummy_c)
        mx.eval(le, lc)
    rerank_ms = 1000.0 * (time.time() - t1) / len(queries)

    total_ms = q_enc_ms + rerank_ms + cross_ms
    out = {
        "n_dev_queries": len(queries),
        "query_encode_06b_ms": round(q_enc_ms, 2),
        "atomic_rerank_top24_ms": round(rerank_ms, 2),
        "cross_17b_top10_readout_ms": round(cross_ms, 2),
        "total_online_ms": round(total_ms, 2),
        "direct_full_17b_ms": round(direct_ms, 2),
        "speedup_vs_direct_e2e": round(direct_ms / total_ms, 2),
        "speedup_vs_direct_readout_only": round(direct_ms / cross_ms, 2),
    }
    print(f"  q_enc={q_enc_ms:.2f}ms + rerank24={rerank_ms:.2f}ms + cross1.7B={cross_ms:.1f}ms = {total_ms:.1f}ms total (vs Direct {direct_ms:.1f}ms -> {direct_ms/total_ms:.2f}x)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Part 4: Sparse Bi-Enc Prefilter + Offline Compile Curve (N=20..500) + B&B Curve (m=2..8)
# ---------------------------------------------------------------------------

def soft_min_energy_timed(ast_list, all_vars, unary_cost, active_rels, lam_rel=1.0, deadline_s=2.0):
    t0 = time.perf_counter()
    vars_list = sorted(all_vars)
    vars_list.sort(key=lambda v: -abs(unary_cost[v][1] - unary_cost[v][0]))
    v_idx = {v: i for i, v in enumerate(vars_list)}
    rels_by_max = [[] for _ in range(len(vars_list))]
    for a, b, r, w in active_rels:
        if a in v_idx and b in v_idx:
            ia, ib = v_idx[a], v_idx[b]
            rels_by_max[max(ia, ib)].append((a, b, r, lam_rel * w))
    rem_min = [0.0] * (len(vars_list) + 1)
    for i in range(len(vars_list) - 1, -1, -1):
        c0, c1 = unary_cost[vars_list[i]]
        rem_min[i] = rem_min[i + 1] + min(c0, c1)
    best = [1e18]
    cur = {v: None for v in vars_list}
    timed_out = [False]
    nodes = [0]

    def dfs(i, e):
        nodes[0] += 1
        if (nodes[0] & 1023) == 0 and (time.perf_counter() - t0) > deadline_s:
            timed_out[0] = True
            return
        if timed_out[0] or e + rem_min[i] >= best[0] - 1e-9:
            return
        all_true = True
        for node in ast_list:
            ev = eval_ast(node, cur)
            if ev is False:
                return
            if ev is None:
                all_true = False
        if i == len(vars_list):
            if all_true and e < best[0]:
                best[0] = e
            return
        v = vars_list[i]
        c0, c1 = unary_cost[v]
        order = (False, True) if c0 <= c1 else (True, False)
        for val in order:
            cur[v] = val
            ne = e + (c1 if val else c0)
            if ne + rem_min[i + 1] < best[0] - 1e-9:
                for a, b, r, rw in rels_by_max[i]:
                    ne += rel_violation_energy(bool(cur[a]), bool(cur[b]), r, rw)
                if ne + rem_min[i + 1] < best[0] - 1e-9:
                    dfs(i + 1, ne)
        cur[v] = None

    dfs(0, 0.0)
    return float((time.perf_counter() - t0) * 1000.0), timed_out[0], nodes[0]


def part4_scaling(parsed, qs, cond_texts, pair_label, gold_rows):
    print("\n=== Part 4A: Real MDCR Sparse Bi-Enc Prefilter Pareto Sweep (n=517) ===", flush=True)
    golds = [(r["q0"], r["q1"], r["q2"]) for r in gold_rows]
    dc = np.load(RESULTS_DIR / "demo_cache_preds.npz", allow_pickle=True)
    g0a = np.load(RESULTS_DIR / "gate0a_oof_preds.npz", allow_pickle=True)
    sel_pairs = [tuple(p) for p in dc["sel_pairs"]]
    p_ens3n = dc["p_ens3_num"]
    inv_idx = [0, 1, 2, 4, 3]
    bi_lookup = {}
    for k, p in enumerate(g0a["pairs"]):
        tp = tuple(p)
        bi_lookup[tp] = g0a["oof_probs"][k]
        bi_lookup[(tp[1], tp[0])] = g0a["oof_probs"][k][inv_idx]
    bi_p_nonnone = np.array([1.0 - float(bi_lookup[p][0]) for p in sel_pairs], dtype=np.float32)

    y_sel = np.array([
        REL_L2I["none" if pair_label.get((a, b), "none") in ("choose one", "potentially conflicting") else pair_label.get((a, b), "none")]
        for a, b in sel_pairs
    ], dtype=np.int32)
    soft_cal1 = [{} for _ in range(len(qs))]
    for ri, rc, pv in zip(dc["oof_rows_i"], dc["oof_rows_c"], dc["oof_cal1"]):
        soft_cal1[int(ri)][str(rc)] = pv

    sweep = []
    for tau_pre in [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65]:
        keep = bi_p_nonnone >= tau_pre
        probs = p_ens3n.copy()
        probs[~keep] = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        mf1, det = rel_f1(y_sel, probs.argmax(1), [1, 2, 3, 4])
        w_rels = rels_from_probs(sel_pairs, probs, tau=0.55)
        preds = [soft_solve_question(parsed, qs[i]["doc_idxs"], soft_cal1[i], w_rels, lam_rel=1.0, energy_thresh=0.45) for i in range(len(qs))]
        y0g, y1g, y2g = zip(*golds)
        y0p, y1p, y2p = zip(*preds)
        row = {
            "tau_pre": tau_pre,
            "kept_frac": float(keep.mean()),
            "skipped_pct": float(100.0 * (1.0 - keep.mean())),
            "rel_macro_f1": float(mf1),
            "conflict_f1": float(det[1][0]),
            "q1_acc": float(np.mean([a == b for a, b in zip(y1g, y1p)])),
            "q1_mf1": macro_f1(y1g, y1p, [False, True]),
            "q2_acc": float(np.mean([a == b for a, b in zip(y2g, y2p)])),
            "q2_mf1": macro_f1(y2g, y2p, [0, 1, 2, 3]),
        }
        sweep.append(row)
        print(f"  tau_pre={tau_pre:.2f} | skipped={row['skipped_pct']:5.1f}% | rel={mf1:.3f} C={det[1][0]:.3f} | q1={100*row['q1_acc']:5.1f}% ({row['q1_mf1']:.3f}) | q2={100*row['q2_acc']:5.1f}% ({row['q2_mf1']:.3f})", flush=True)

    print("\n=== Part 4B: Offline Compile Scaling Curve (N=20..500 docs, 6 clauses/doc) ===", flush=True)
    # Measure actual Bi-Enc head scoring throughput on M4 Pro (64-1024 pairs batch)
    bi = EnergyRelationHead(d=1024, h=256)
    bi.load_weights(list(mx.load(str(CART_DIR / "mdcr_bienc_fp16.safetensors")).items()))
    bi.set_dtype(mx.float32)
    bu = mx.array(np.random.randn(4096, 1024).astype(np.float32))
    bv = mx.array(np.random.randn(4096, 1024).astype(np.float32))
    _ = bi(bu[:256], bv[:256], training=False); mx.eval(_)
    tb = time.perf_counter()
    for _ in range(5):
        out = bi(bu, bv, training=False)
        mx.eval(out)
    bi_head_ms_per_pair = 1000.0 * (time.perf_counter() - tb) / (5 * 4096)

    g6c = json.load(open(RESULTS_DIR / "gate6c_baselines_summary.json"))
    cross_ms_sym = float(g6c["linear_and_cost"]["offline_compile_cost"]["ms_per_symmetric_pair_bs16"])
    bi_enc_ms_clause = float(g6c["linear_and_cost"]["offline_compile_cost"]["bienc_06b_only_reencode_ms_per_clause"])

    # Pick sparse ratio at tau_pre=0.20 (report exact k-capped O(N*k) curve with k=20 candidate pairs per clause)
    c_per_doc = 6
    k_top = 20
    compile_curve = []
    for N in [20, 50, 100, 200, 500]:
        C = N * c_per_doc
        # Cross-document pairs only: C*(C-c_per_doc)/2
        naive_pairs = C * (C - c_per_doc) // 2
        # Sparse top-k gated Cross-1.7B: min(naive_pairs, C * k_top // 2)  (O(N*k))
        sparse_pairs = min(naive_pairs, (C * k_top) // 2)
        bi_encode_s = C * bi_enc_ms_clause / 1000.0
        bi_score_s = naive_pairs * bi_head_ms_per_pair / 1000.0
        naive_cross_s = bi_encode_s + (naive_pairs * cross_ms_sym / 1000.0)
        sparse_cross_s = bi_encode_s + bi_score_s + (sparse_pairs * cross_ms_sym / 1000.0)
        bi_only_s = bi_encode_s + bi_score_s
        row = {
            "N_docs": N, "n_clauses": C,
            "naive_cross_pairs": naive_pairs, "sparse_cross_pairs": sparse_pairs,
            "naive_cross_s": round(naive_cross_s, 1),
            "sparse_cross_s": round(sparse_cross_s, 1),
            "bienc_only_s": round(bi_only_s, 2),
        }
        compile_curve.append(row)
        print(f"  N={N:3d} ({C:4d} cl) | naiveCross={naive_cross_s:8.1f}s | sparseTop{k_top}={sparse_cross_s:7.1f}s ({naive_cross_s/sparse_cross_s:.1f}x) | BiOnly={bi_only_s:6.2f}s", flush=True)

    print("\n=== Part 4C: Organ 3 Exact Branch-and-Bound Scaling (m=2..8 docs, 6 clauses/doc) ===", flush=True)
    rng = np.random.default_rng(2026)
    bnb_curve = []
    for m in [2, 3, 4, 5, 6, 8]:
        lats, tos, nodes_l = [], 0, []
        for _ in range(30):
            all_vars = [f"d{d}-c{c}" for d in range(m) for c in range(6)]
            # Realistic MDCR-like AST: AND of 4 direct vars + 1 OR pair
            asts = [["AND", [["VAR", f"d{d}-c0"], ["VAR", f"d{d}-c1"], ["VAR", f"d{d}-c2"],
                             ["VAR", f"d{d}-c3"], ["OR", [["VAR", f"d{d}-c4"], ["VAR", f"d{d}-c5"]]]]] for d in range(m)]
            unary = {}
            for v in all_vars:
                # Realistic noisy Soft-IR skewed toward T with uncertainty
                u_type = rng.choice([0, 1, 2], p=[0.20, 0.55, 0.25])
                if u_type == 0:
                    pF, pT, pU = rng.uniform(0.55, 0.90), rng.uniform(0.05, 0.25), 0.1
                elif u_type == 1:
                    pF, pT, pU = rng.uniform(0.05, 0.25), rng.uniform(0.55, 0.90), 0.1
                else:
                    pF, pT, pU = 0.20, 0.20, 0.60
                s = pF + pT + pU
                pF, pT, pU = pF / s, pT / s, pU / s
                c0 = -np.log(max(pF + 0.5 * pU, 1e-4))
                c1 = -np.log(max(pT + 0.5 * pU, 1e-4))
                mn = min(c0, c1)
                unary[v] = (float(c0 - mn), float(c1 - mn))
            # Cross-doc edges at 8% density (conflicting / including / equivalent)
            rels = []
            for d1 in range(m):
                for d2 in range(d1 + 1, m):
                    for c1 in range(6):
                        for c2 in range(6):
                            if rng.random() < 0.08:
                                rt = rng.choice(["conflicting", "including", "equivalent"])
                                rels.append((f"d{d1}-c{c1}", f"d{d2}-c{c2}", str(rt), float(rng.uniform(0.6, 0.98))))
            ms, to, nd = soft_min_energy_timed(asts, all_vars, unary, rels, lam_rel=1.0, deadline_s=2.0)
            lats.append(ms)
            tos += int(to)
            nodes_l.append(nd)
        row = {
            "m_docs": m, "n_vars": m * 6,
            "median_ms": round(float(np.median(lats)), 3),
            "p95_ms": round(float(np.percentile(lats, 95)), 3),
            "max_ms": round(float(np.max(lats)), 3),
            "timeouts_of_30": int(tos),
            "median_nodes": int(np.median(nodes_l)),
        }
        bnb_curve.append(row)
        print(f"  m={m} ({m*6:2d} vars) | med={row['median_ms']:7.2f}ms | p95={row['p95_ms']:7.2f}ms | max={row['max_ms']:7.2f}ms | to={tos}/30 | medNodes={row['median_nodes']}", flush=True)

    return {
        "sparse_prefilter_sweep_mdcr": sweep,
        "bienc_head_ms_per_pair": round(bi_head_ms_per_pair, 6),
        "compile_curve_top_k20": compile_curve,
        "bnb_active_set_curve": bnb_curve,
    }


def main():
    t_all = time.time()
    docs, parsed, qs, cond_texts, doc_conds, _, pair_label = load_mdcr()
    gold_rows = json.load(open(DATA_DIR / "mdcr_gold.json"))

    out = {
        "table2_n10_nested": part1_table2_n10_nested(gold_rows),
        "table3_controls_and_mcnemar": part2_param_matched_and_mcnemar(docs, parsed, qs, cond_texts, doc_conds, pair_label, gold_rows),
        "cqa_e2e_latency": part3_cqa_latency(),
        "scaling": part4_scaling(parsed, qs, cond_texts, pair_label, gold_rows),
        "total_runtime_s": round(time.time() - t_all, 1),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH} in {out['total_runtime_s']}s")


if __name__ == "__main__":
    main()
