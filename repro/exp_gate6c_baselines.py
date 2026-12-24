"""Gate 6C: Same-Supervision External & Neuro-Symbolic Baselines + Offline Compile Cost.

Closes P-Accept Gap #1 ("No external neuro-symbolic or same-supervision baselines")
and Gap #4 ("Unreported offline Cross-1.7B h_cross compile cost"):
  --part linear_cost : Supervised LogReg (0.6B), Bilinear NLI (0.6B), LogReg (Cross-1.7B)
                       4-fold doc-OOF on MDCR 4,200 pairs + n=517 E2E + measured offline h_cross ms/pair
  --part symbcot     : External SymbCoT-style structured symbolic prompting (Qwen3-1.7B, MDCR n=60)
  --part lora_cqa    : Same-supervision Qwen3-1.7B LoRA Direct on ConditionalQA (436 train -> 59 unseen URLs)
  --part lora_mdcr   : Same-supervision Qwen3-1.7B LoRA Direct on MDCR (4-fold doc-disjoint OOF on n=60)
  --part merge       : Merge all part JSONs into results/gate6c_baselines_summary.json
"""
import argparse
import gc
import json
import re
import subprocess
import sys
import time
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
from exp_gate1_conditionalqa import gold_label_4way, strip_html
from exp_gate1_plane_b_cross_ft import make_prompt_ids, rel_f1
from exp_gate3a_cqa_atomic import LBLS as CQA_LBLS, L2I as CQA_L2I
from exp_gate3b_mdcr_full517 import bootstrap_ci, exact_mcnemar_p
from exp_gate4c_cqa_upgrade import build_contextualized_chunks, is_decision, is_wh_question
from exp_plane_b_verifier import L2I as REL_L2I, doc_of, mlx_flatten_params
from exp_soft_energy_diag import soft_solve_question
from mdcr_eval_core import load_mdcr

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
QWEN17B = "/Volumes/1Tb/models/Qwen3-1.7B"
PY = sys.executable

PARTS_DIR = RESULTS_DIR / "gate6c_parts"


# ---------------------------------------------------------------------------
# Part 1: Supervised Linear / Bilinear Relation Baselines + Offline Cost
# ---------------------------------------------------------------------------

class BilinearRelHead(nn.Module):
    """Low-rank bilinear compatibility head: z_u^T W_r z_v + linear."""
    def __init__(self, d=1024, r=64, n_cls=5):
        super().__init__()
        self.proj = nn.Linear(d, r, bias=False)
        self.W = mx.random.normal((n_cls, r, r)) * 0.02
        self.lin = nn.Linear(2 * r, n_cls)

    def __call__(self, u, v):
        zu = self.proj(u)  # (B, r)
        zv = self.proj(v)  # (B, r)
        # (B, n_cls): sum_{i,j} zu_i W_{c,i,j} zv_j
        zv_w = mx.einsum("br,crk->bck", zv, self.W)
        bi = mx.einsum("br,bcr->bc", zu, zv_w)
        return bi + self.lin(mx.concatenate([zu, zv], axis=-1))


class LinearRelHead(nn.Module):
    def __init__(self, in_dim, n_cls=5):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_cls)

    def __call__(self, x):
        return self.fc(x)


def train_simple_rel_fold(model, X_tr, y_tr, X_va, epochs=45, lr=1e-2, wd=1e-2, bs=256, seed=42, bilinear=False):
    mx.random.seed(seed); np.random.seed(seed)
    cnts = np.bincount(y_tr, minlength=5).astype(np.float32)
    w = np.sqrt(cnts.sum() / np.maximum(cnts, 1.0))
    w = np.minimum(w / w.mean(), 4.0)
    w_mx = mx.array(w, dtype=mx.float32)
    opt = optim.AdamW(learning_rate=lr, weight_decay=wd)

    if bilinear:
        u_tr, v_tr = X_tr
        u_va, v_va = X_va
        def loss_fn(m, ub, vb, yb):
            return mx.mean(nn.losses.cross_entropy(m(ub, vb), yb, reduction="none") * w_mx[yb])
        lg = nn.value_and_grad(model, loss_fn)
        N = len(y_tr)
        for _ in range(epochs):
            perm = np.random.permutation(N)
            for s in range(0, N, bs):
                idx = perm[s:s + bs]
                _, gr = lg(model, mx.array(u_tr[idx]), mx.array(v_tr[idx]), mx.array(y_tr[idx]))
                opt.update(model, gr); mx.eval(model.parameters(), opt.state)
        ps = []
        for s in range(0, len(u_va), 512):
            p = mx.softmax(model(mx.array(u_va[s:s+512]), mx.array(v_va[s:s+512])), axis=-1)
            mx.eval(p); ps.append(np.array(p, np.float32))
        return np.concatenate(ps, axis=0)
    else:
        def loss_fn(m, xb, yb):
            return mx.mean(nn.losses.cross_entropy(m(xb), yb, reduction="none") * w_mx[yb])
        lg = nn.value_and_grad(model, loss_fn)
        N = len(y_tr)
        for _ in range(epochs):
            perm = np.random.permutation(N)
            for s in range(0, N, bs):
                idx = perm[s:s + bs]
                _, gr = lg(model, mx.array(X_tr[idx]), mx.array(y_tr[idx]))
                opt.update(model, gr); mx.eval(model.parameters(), opt.state)
        ps = []
        for s in range(0, len(X_va), 512):
            p = mx.softmax(model(mx.array(X_va[s:s+512])), axis=-1)
            mx.eval(p); ps.append(np.array(p, np.float32))
        return np.concatenate(ps, axis=0)


def rels_from_probs(pairs, probs, tau=0.55):
    rels = []
    for (a, b), pv in zip(pairs, probs):
        lbl = int(np.argmax(pv))
        if lbl == 0 or float(pv[lbl]) < tau:
            continue
        conf = float(pv[lbl])
        if lbl == 1: rels.append((a, b, "conflicting", conf))
        elif lbl == 2: rels.append((a, b, "equivalent", conf))
        elif lbl == 3: rels.append((a, b, "including", conf))
        elif lbl == 4: rels.append((b, a, "including", conf))
    return rels


def run_linear_and_cost():
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Part 1: Supervised Linear/Bilinear Baselines (MDCR 4,200 pairs, 4-fold doc-OOF) ===", flush=True)
    _, parsed, qs, cond_texts, doc_conds, _, pair_label = load_mdcr()
    gold_rows = json.load(open(DATA_DIR / "mdcr_gold.json"))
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

    X_bi_lin = np.concatenate([u_sel, v_sel, np.abs(u_sel - v_sel), u_sel * v_sel], axis=1)
    X_cr_lin = np.concatenate([h_ab, h_ba], axis=1)

    rng = np.random.default_rng(2026)
    doc_perm = rng.permutation(20)
    folds = [set(int(x) for x in doc_perm[k * 5:(k + 1) * 5]) for k in range(4)]

    # Load OOF Cal1 Soft-IR probs from demo_cache_preds
    dc = np.load(RESULTS_DIR / "demo_cache_preds.npz", allow_pickle=True)
    soft_cal1 = [{} for _ in range(len(qs))]
    for ri, rc, pv in zip(dc["oof_rows_i"], dc["oof_rows_c"], dc["oof_cal1"]):
        soft_cal1[int(ri)][str(rc)] = pv

    def eval_e2e(probs, label, params):
        mf1, det = rel_f1(y_sel, probs.argmax(1), [1, 2, 3, 4])
        w_rels = rels_from_probs(sel_pairs, probs, tau=0.55)
        preds = [soft_solve_question(parsed, qs[i]["doc_idxs"], soft_cal1[i], w_rels, lam_rel=1.0, energy_thresh=0.45) for i in range(len(qs))]
        y0g, y1g, y2g = zip(*golds)
        y0p, y1p, y2p = zip(*preds)
        res = {
            "params": int(params),
            "rel_macro_f1": float(mf1),
            "conflict_f1": float(det[1][0]),
            "eq_f1": float(det[2][0]),
            "incl_f1": float(0.5 * (det[3][0] + det[4][0])),
            "q0_acc": float(np.mean([a == b for a, b in zip(y0g, y0p)])),
            "q0_mf1": macro_f1(y0g, y0p, [False, True]),
            "q1_acc": float(np.mean([a == b for a, b in zip(y1g, y1p)])),
            "q1_mf1": macro_f1(y1g, y1p, [False, True]),
            "q2_acc": float(np.mean([a == b for a, b in zip(y2g, y2p)])),
            "q2_mf1": macro_f1(y2g, y2p, [0, 1, 2, 3]),
            "preds": [[bool(a), bool(b), int(c)] for a, b, c in preds],
        }
        print(f"  {label:28s} ({params/1e3:6.1f}K) | relM-F1={mf1:.3f} Conf={det[1][0]:.3f} | q0={100*res['q0_acc']:5.1f}% ({res['q0_mf1']:.3f}) | q1={100*res['q1_acc']:5.1f}% ({res['q1_mf1']:.3f}) | q2={100*res['q2_acc']:5.1f}% ({res['q2_mf1']:.3f})", flush=True)
        return res

    inv_map = np.array([0, 1, 2, 4, 3], dtype=np.int32)
    out = {}

    # 1. LogReg (0.6B)
    oof_bl = np.zeros((len(sel_pairs), 5), dtype=np.float32); cnt = np.zeros(len(sel_pairs), dtype=np.int32)
    n_par = 0
    for k, held in enumerate(folds):
        in_a = np.array([int(d) in held for d in da_sel]); in_b = np.array([int(d) in held for d in db_sel])
        tr = (~in_a) & (~in_b); va = (in_a | in_b)
        m = LinearRelHead(X_bi_lin.shape[1], 5)
        n_par = sum(p.size for p in mlx_flatten_params(m.parameters()))
        pv = train_simple_rel_fold(m, X_bi_lin[tr], y_sel[tr], X_bi_lin[va], epochs=40, lr=3e-3, wd=2e-2, seed=10 + k)
        oof_bl[va] += pv; cnt[va] += 1
    out["logreg_06b"] = eval_e2e(oof_bl / np.maximum(cnt[:, None], 1), "LogReg (0.6B)", n_par)

    # 2. Bilinear NLI (0.6B)
    oof_bi = np.zeros((len(sel_pairs), 5), dtype=np.float32); cnt = np.zeros(len(sel_pairs), dtype=np.int32)
    for k, held in enumerate(folds):
        in_a = np.array([int(d) in held for d in da_sel]); in_b = np.array([int(d) in held for d in db_sel])
        tr = (~in_a) & (~in_b); va = (in_a | in_b)
        m = BilinearRelHead(1024, r=64, n_cls=5)
        n_par = sum(p.size for p in mlx_flatten_params(m.parameters()))
        pv = train_simple_rel_fold(m, (u_sel[tr], v_sel[tr]), y_sel[tr], (u_sel[va], v_sel[va]), epochs=40, lr=2e-3, wd=2e-2, seed=20 + k, bilinear=True)
        oof_bi[va] += pv; cnt[va] += 1
    out["bilinear_06b"] = eval_e2e(oof_bi / np.maximum(cnt[:, None], 1), "Bilinear NLI (0.6B)", n_par)

    # 3. LogReg (Cross-1.7B)
    oof_cr = np.zeros((len(sel_pairs), 5), dtype=np.float32); cnt = np.zeros(len(sel_pairs), dtype=np.int32)
    for k, held in enumerate(folds):
        in_a = np.array([int(d) in held for d in da_sel]); in_b = np.array([int(d) in held for d in db_sel])
        tr = (~in_a) & (~in_b); va = (in_a | in_b)
        m = LinearRelHead(X_cr_lin.shape[1], 5)
        n_par = sum(p.size for p in mlx_flatten_params(m.parameters()))
        pv = train_simple_rel_fold(m, X_cr_lin[tr], y_sel[tr], X_cr_lin[va], epochs=40, lr=3e-3, wd=3e-2, seed=30 + k)
        oof_cr[va] += pv; cnt[va] += 1
    out["logreg_cross17b"] = eval_e2e(oof_cr / np.maximum(cnt[:, None], 1), "LogReg (Cross-1.7B)", n_par)

    # 4. Reference: Ens3Way+Num (same cache) for exact McNemar!
    out["ens3way_num_ref"] = eval_e2e(dc["p_ens3_num"], "Ens3Way+Num OOF (ref)", 887429)
    mc = {}
    for key in ["logreg_06b", "bilinear_06b", "logreg_cross17b"]:
        mc[key] = {}
        for qi_i, qn in enumerate(["q0", "q1", "q2"]):
            co = [out["ens3way_num_ref"]["preds"][i][qi_i] == golds[i][qi_i] for i in range(len(qs))]
            cb = [out[key]["preds"][i][qi_i] == golds[i][qi_i] for i in range(len(qs))]
            pv, w, l = exact_mcnemar_p(co, cb)
            mc[key][qn] = {"w": w, "l": l, "p": pv}
    print("  McNemar Ens3Way+Num vs Linear/Bilinear:", mc, flush=True)

    # Strip full pred arrays before saving compact summary
    for k in out:
        del out[k]["preds"]

    # Measured offline Cross-1.7B h_cross extraction cost (real M4 Pro benchmark!)
    print("\n=== Measuring Offline Cross-1.7B h_cross Extraction Rate ===", flush=True)
    lm, tok = lm_load(QWEN17B)
    bb = lm.model
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    bench_pairs = sel_pairs[:80]
    ids_b = [make_prompt_ids(tok, cond_texts[a], cond_texts[b]) for a, b in bench_pairs]
    # Warmup 1 batch of 16
    seqs = ids_b[:16]; lens = [len(q) for q in seqs]; L = max(lens)
    arr = np.full((16, L), pad_id, dtype=np.int32)
    for bi, q in enumerate(seqs): arr[bi, :len(q)] = q
    h = bb(mx.array(arr)); mx.eval(h)
    # Timed 4 batches of 16 = 64 directed pairs
    t0 = time.time()
    for s in range(16, 80, 16):
        seqs = ids_b[s:s + 16]; lens = [len(q) for q in seqs]; L = max(lens)
        arr = np.full((16, L), pad_id, dtype=np.int32)
        for bi, q in enumerate(seqs): arr[bi, :len(q)] = q
        h = bb(mx.array(arr))
        g = h[mx.arange(16), mx.array([ln - 1 for ln in lens], dtype=mx.int32), :]
        mx.eval(g)
    dt = time.time() - t0
    ms_per_dir = 1000.0 * dt / 64.0
    ms_per_sym = 2.0 * ms_per_dir
    n_active = len(sel_pairs)  # 4,200 symmetric pairs
    n_new_doc_sym = 6 * (len(cond_ids) - 6)  # ~738 pairs for a new 6-clause doc vs 19 existing
    offline_cost = {
        "ms_per_directed_pair_bs16": round(ms_per_dir, 2),
        "ms_per_symmetric_pair_bs16": round(ms_per_sym, 2),
        "full_20doc_4200_sym_pairs_s": round(n_active * ms_per_sym / 1000.0, 1),
        "new_6clause_doc_sym_pairs": int(n_new_doc_sym),
        "new_6clause_doc_compile_s": round(n_new_doc_sym * ms_per_sym / 1000.0, 1),
        "amortized_ms_per_query_517": round(n_active * ms_per_sym / 517.0, 1),
        "online_query_ms_kv": 962.0,
        "bienc_06b_only_reencode_ms_per_clause": 15.2,
    }
    print("  Offline cost:", offline_cost, flush=True)
    del lm, bb, tok; mx.clear_cache(); gc.collect()

    p_out = PARTS_DIR / "linear_cost.json"
    json.dump({"supervised_linear_bilinear": out, "mcnemar_vs_ens3n": mc, "offline_compile_cost": offline_cost}, open(p_out, "w"), indent=2)
    print(f"Saved {p_out}")


# ---------------------------------------------------------------------------
# Part 2: SymbCoT-Style External Neuro-Symbolic Prompting (MDCR n=60)
# ---------------------------------------------------------------------------

SYMB_SYS = (
    "You solve multi-document scholarship eligibility using Symbolic Chain-of-Thought (SymbCoT).\n"
    "Step 1: List key applicant facts and check each scholarship's conditions as T (True), F (False), or U (Unknown).\n"
    "Step 2: Explicitly identify any cross-document conflicts, equivalences, or inclusions between scholarships.\n"
    "Step 3: Output ONLY a final JSON object on the last line:\n"
    '{"q0": true/false, "q1": true/false, "q2": 0/1/2/3}'
)


def run_symbcot():
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Part 2: SymbCoT-Style Prompting (Qwen3-1.7B, MDCR n=60) ===", flush=True)
    docs, _, qs, cond_texts, doc_conds, _, _ = load_mdcr()
    gold_rows = json.load(open(DATA_DIR / "mdcr_gold.json"))
    idxs = json.load(open(RESULTS_DIR / "gate0b_e2e_qwen17b.json"))["idxs"]

    lm, tok = lm_load(QWEN17B)
    sampler = make_sampler(temp=0.0)
    preds, dts = [], []
    valid = 0
    trunc = 0
    t0 = time.time()
    for pos, qi in enumerate(idxs):
        q = qs[qi]
        doc_blk = "\n\n".join(
            f"Scholarship {di} ({docs[di]['title']}):\n" + "\n".join(f"  - {c}: {cond_texts[c]}" for c in doc_conds[di])
            for di in q["doc_idxs"]
        )
        usr = f"Profile: {q['scenario']}\n\n{doc_blk}\n\nSolve Step 1 -> Step 2 -> Step 3 JSON."
        msgs = [{"role": "system", "content": SYMB_SYS}, {"role": "user", "content": usr}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ts = time.time()
        resp = generate(lm, tok, prompt=prompt, max_tokens=1024, sampler=sampler, verbose=False)
        dt = time.time() - ts
        dts.append(dt)
        obj = parse_json_obj(resp)
        if obj and all(k in obj for k in ("q0", "q1", "q2")):
            try:
                preds.append((bool(obj["q0"]), bool(obj["q1"]), int(obj["q2"])))
                valid += 1
            except Exception:
                preds.append((None, None, None))
                trunc += 1
        else:
            preds.append((None, None, None))
            trunc += 1
        if (pos + 1) % 15 == 0 or pos + 1 == len(idxs):
            print(f"  [SymbCoT] {pos+1}/{len(idxs)} | valid={valid} | avg={np.mean(dts):.2f}s", flush=True)

    golds = [(gold_rows[i]["q0"], gold_rows[i]["q1"], gold_rows[i]["q2"]) for i in idxs]
    y0g, y1g, y2g = zip(*golds)
    y0p = [p[0] for p in preds]; y1p = [p[1] for p in preds]; y2p = [p[2] for p in preds]
    # Count invalid as wrong
    res = {
        "n": len(idxs), "valid": valid, "invalid": trunc,
        "q0_acc": float(np.mean([a == b for a, b in zip(y0g, y0p)])),
        "q0_mf1": macro_f1(y0g, [False if x is None else x for x in y0p], [False, True]),
        "q1_acc": float(np.mean([a == b for a, b in zip(y1g, y1p)])),
        "q1_mf1": macro_f1(y1g, [False if x is None else x for x in y1p], [False, True]),
        "q2_acc": float(np.mean([a == b for a, b in zip(y2g, y2p)])),
        "q2_mf1": macro_f1(y2g, [-1 if x is None else x for x in y2p], [0, 1, 2, 3]),
        "avg_ms": float(1000.0 * np.mean(dts)),
    }
    print(f"  SymbCoT n=60 | valid={valid}/60 | q0={100*res['q0_acc']:.1f}% ({res['q0_mf1']:.3f}) | q1={100*res['q1_acc']:.1f}% ({res['q1_mf1']:.3f}) | q2={100*res['q2_acc']:.1f}% ({res['q2_mf1']:.3f}) | {res['avg_ms']:.0f}ms", flush=True)
    p_out = PARTS_DIR / "symbcot_n60.json"
    json.dump(res, open(p_out, "w"), indent=2)
    del lm, tok; mx.clear_cache(); gc.collect()


# ---------------------------------------------------------------------------
# Part 3: Same-Supervision Qwen3-1.7B LoRA on ConditionalQA (436 -> 59 URLs)
# ---------------------------------------------------------------------------

CQA_SYS = (
    "Read the UK government policy and the user's scenario, then answer the question with EXACTLY ONE token:\n"
    "YES (clearly yes, no extra condition)\n"
    "NO (clearly no, no extra condition)\n"
    "COND (yes or no only if additional unmentioned conditions hold)\n"
    "NA (not answerable from the policy)"
)


def run_lora_cqa():
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Part 3: Same-Supervision Qwen3-1.7B LoRA on ConditionalQA (436 -> 59 URLs) ===", flush=True)
    cqa_dir = DATA_DIR / "conditionalqa"
    docs = json.load(open(cqa_dir / "documents.json"))
    train = json.load(open(cqa_dir / "train.json"))
    dev = json.load(open(cqa_dir / "dev.json"))
    url2doc = {d["url"]: d for d in docs}
    tr_urls = {x["url"] for x in train}
    dv_urls = {x["url"] for x in dev}
    assert len(tr_urls & dv_urls) == 0

    tr_dec = [x for x in train if is_decision(x)]
    dv_dec = [x for x in dev if is_decision(x)]
    dv_as153 = np.array([not is_wh_question(x["question"]) for x in dv_dec], dtype=bool)
    doc_txt = {u: "\n".join(raw for raw, _ in build_contextualized_chunks(url2doc[u]))[:5000] for u in (tr_urls | dv_urls)}

    lora_data = DATA_DIR / "lora_cqa"
    lora_data.mkdir(parents=True, exist_ok=True)
    # Split 30 train URLs strictly inside train for valid.jsonl (ZERO dev peeking!)
    rng = np.random.default_rng(2026)
    val_urls = set(rng.choice(sorted(tr_urls), size=30, replace=False).tolist())
    # Use exact prompt/completion format with enable_thinking=False so 100% of masked loss targets the label token (zero <think> tokens!)
    from transformers import AutoTokenizer
    cqa_tok = AutoTokenizer.from_pretrained(QWEN17B)
    tr_rows, va_rows = [], []
    for x in tr_dec:
        lbl = gold_label_4way(x)
        usr = f"Policy:\n{doc_txt[x['url']]}\n\nScenario: {x['scenario']}\nQuestion: {x['question']}\n\nAnswer:"
        pr = cqa_tok.apply_chat_template([{"role": "system", "content": CQA_SYS}, {"role": "user", "content": usr}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        obj = {"prompt": pr, "completion": lbl}
        if x["url"] in val_urls:
            va_rows.append(obj)
        else:
            tr_rows.append(obj)
    for fn, rows in [("train.jsonl", tr_rows), ("valid.jsonl", va_rows), ("test.jsonl", va_rows[:10])]:
        with open(lora_data / fn, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    adapter_dir = RESULTS_DIR / "lora_cqa_17b"
    for old_f in adapter_dir.glob("*.safetensors"):
        old_f.unlink()
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        PY, "-m", "mlx_lm", "lora",
        "--model", QWEN17B,
        "--train", "--mask-prompt",
        "--data", str(lora_data),
        "--num-layers", "8",
        "--batch-size", "2",
        "--iters", "200",
        "--learning-rate", "5e-5",
        "--max-seq-length", "1536",
        "--grad-checkpoint",
        "--steps-per-report", "50",
        "--steps-per-eval", "100",
        "--val-batches", "10",
        "--adapter-path", str(adapter_dir),
        "--seed", "42",
    ]
    t_tr = time.time()
    print("  Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    train_s = time.time() - t_tr
    adapter_bytes = sum(p.stat().st_size for p in adapter_dir.glob("*.safetensors"))
    print(f"  LoRA train finished in {train_s:.1f}s | adapter={adapter_bytes/1024/1024:.2f} MB", flush=True)

    # Evaluate strictly on 157 unseen-URL dev items
    lm, tok = lm_load(QWEN17B, adapter_path=str(adapter_dir))
    sampler = make_sampler(temp=0.0)
    preds, dts = [], []
    for k, x in enumerate(dv_dec):
        usr = f"Policy:\n{doc_txt[x['url']]}\n\nScenario: {x['scenario']}\nQuestion: {x['question']}\n\nAnswer:"
        msgs = [{"role": "system", "content": CQA_SYS}, {"role": "user", "content": usr}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ts = time.time()
        resp = generate(lm, tok, prompt=prompt, max_tokens=6, sampler=sampler, verbose=False).strip().upper()
        dts.append(time.time() - ts)
        if "COND" in resp: pl = "COND"
        elif resp.startswith("NA") or "NOT" in resp: pl = "NA"
        elif "NO" in resp: pl = "NO"
        elif "YES" in resp: pl = "YES"
        else: pl = "YES"
        preds.append(pl)
        if (k + 1) % 40 == 0 or k + 1 == len(dv_dec):
            print(f"  [LoRA CQA eval] {k+1}/{len(dv_dec)} ({1000*np.mean(dts):.0f} ms/item)", flush=True)

    g157 = [gold_label_4way(x) for x in dv_dec]
    g153 = [g for g, m in zip(g157, dv_as153) if m]
    p153 = [p for p, m in zip(preds, dv_as153) if m]
    avg_ms = float(1000.0 * np.mean(dts))
    dc = np.load(RESULTS_DIR / "demo_cache_preds.npz")
    shared_p = [CQA_LBLS[int(i)] for i in dc["cqa_dv_probs_nometa_bal"].argmax(1)]
    shared_153 = [p for p, m in zip(shared_p, dv_as153) if m]

    def summarize(gt, pr, sh_pr):
        corr = np.array([a == b for a, b in zip(gt, pr)])
        acc, lo, hi = bootstrap_ci(corr, R=10000, seed=2026)
        mf1 = macro_f1(gt, pr, CQA_LBLS)
        rec = {l: sum(1 for a, b in zip(gt, pr) if a == l and b == l) / max(1, sum(1 for a in gt if a == l)) for l in CQA_LBLS}
        pv, w, l = exact_mcnemar_p([a == b for a, b in zip(gt, sh_pr)], corr.tolist())
        return {"acc": acc, "ci95": [lo, hi], "mf1": mf1, "recall": rec, "mcnemar_shared_vs_lora": {"w": w, "l": l, "p": pv}}

    r157 = summarize(g157, preds, shared_p)
    r153 = summarize(g153, p153, shared_153)
    print(f"  LoRA CQA n=157 | Acc={100*r157['acc']:.1f}% | M-F1={r157['mf1']:.3f} | R={r157['recall']} | {avg_ms:.0f}ms | Shared vs LoRA: {r157['mcnemar_shared_vs_lora']}", flush=True)
    print(f"  LoRA CQA n=153 | Acc={100*r153['acc']:.1f}% | M-F1={r153['mf1']:.3f} | R={r153['recall']} | {avg_ms:.0f}ms", flush=True)
    out = {
        "train_items": len(tr_rows), "val_items_inside_train": len(va_rows),
        "train_s": round(train_s, 1), "adapter_mb": round(adapter_bytes / 1024 / 1024, 2),
        "avg_ms": avg_ms, "n157": r157, "n153": r153,
    }
    json.dump(out, open(PARTS_DIR / "lora_cqa.json", "w"), indent=2)
    del lm, tok; mx.clear_cache(); gc.collect()


# ---------------------------------------------------------------------------
# Part 4: Same-Supervision Qwen3-1.7B LoRA on MDCR (4-fold doc-OOF on n=60)
# ---------------------------------------------------------------------------

MDCR_SYS = (
    "Given an applicant profile and scholarship requirements, determine eligibility:\n"
    "q0: is at least one scholarship eligible? (true/false)\n"
    "q1: are ALL scholarships simultaneously eligible without conflicts? (true/false)\n"
    "q2: maximum number of simultaneously eligible scholarships (integer 0..K)\n"
    'Reply ONLY with JSON: {"q0": true/false, "q1": true/false, "q2": int}'
)


def run_lora_mdcr():
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Part 4: Same-Supervision Qwen3-1.7B LoRA on MDCR (4-fold doc-disjoint OOF, n=60) ===", flush=True)
    docs, _, qs, cond_texts, doc_conds, _, _ = load_mdcr()
    gold_rows = json.load(open(DATA_DIR / "mdcr_gold.json"))
    idxs60 = json.load(open(RESULTS_DIR / "gate0b_e2e_qwen17b.json"))["idxs"]

    rng = np.random.default_rng(2026)
    doc_perm = rng.permutation(20)
    folds = [set(int(x) for x in doc_perm[k * 5:(k + 1) * 5]) for k in range(4)]
    fold_of_doc = {d: fk for fk, fh in enumerate(folds) for d in fh}

    def fmt_usr(qi):
        q = qs[qi]
        doc_blk = "\n".join(
            f"Doc {di} ({docs[di]['title']}): " + " | ".join(cond_texts[c] for c in doc_conds[di])
            for di in q["doc_idxs"]
        )[:4200]
        return f"Profile: {q['scenario']}\n\nScholarships:\n{doc_blk}\n\nJSON:"

    preds60 = [None] * len(idxs60)
    dts = []
    valid = 0
    total_train_s = 0.0
    adapter_mb = 0.0

    from transformers import AutoTokenizer
    mdcr_tok = AutoTokenizer.from_pretrained(QWEN17B)
    for k, held in enumerate(folds):
        tr_idxs = [i for i in range(len(qs)) if all(d not in held for d in qs[i]["doc_idxs"])]
        va_pos = [p for p, qi in enumerate(idxs60) if min(fold_of_doc[d] for d in qs[qi]["doc_idxs"]) == k]
        if not va_pos:
            continue
        fd = DATA_DIR / f"lora_mdcr_f{k}"
        fd.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in tr_idxs:
            g = gold_rows[i]
            ans = json.dumps({"q0": bool(g["q0"]), "q1": bool(g["q1"]), "q2": int(g["q2"])})
            pr = mdcr_tok.apply_chat_template([{"role": "system", "content": MDCR_SYS}, {"role": "user", "content": fmt_usr(i)}],
                                              tokenize=False, add_generation_prompt=True, enable_thinking=False)
            rows.append({"prompt": pr, "completion": ans})
        with open(fd / "train.jsonl", "w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        with open(fd / "valid.jsonl", "w") as f:
            for r in rows[:12]: f.write(json.dumps(r) + "\n")
        with open(fd / "test.jsonl", "w") as f:
            for r in rows[:6]: f.write(json.dumps(r) + "\n")

        ad = RESULTS_DIR / f"lora_mdcr_f{k}"
        for old_f in ad.glob("*.safetensors"):
            old_f.unlink()
        ad.mkdir(parents=True, exist_ok=True)
        cmd = [
            PY, "-m", "mlx_lm", "lora",
            "--model", QWEN17B,
            "--train", "--mask-prompt",
            "--data", str(fd),
            "--num-layers", "8",
            "--batch-size", "2",
            "--iters", "100",
            "--learning-rate", "5e-5",
            "--max-seq-length", "1536",
            "--grad-checkpoint",
            "--steps-per-report", "50",
            "--steps-per-eval", "100",
            "--val-batches", "5",
            "--adapter-path", str(ad),
            "--seed", str(42 + k),
        ]
        print(f"  [MDCR LoRA fold {k}] train={len(tr_idxs)} clean scenarios | eval={len(va_pos)} OOF n=60 items", flush=True)
        ts = time.time()
        subprocess.run(cmd, check=True)
        total_train_s += time.time() - ts
        adapter_mb = sum(p.stat().st_size for p in ad.glob("*.safetensors")) / 1024 / 1024

        lm, tok = lm_load(QWEN17B, adapter_path=str(ad))
        sampler = make_sampler(temp=0.0)
        for p in va_pos:
            qi = idxs60[p]
            msgs = [{"role": "system", "content": MDCR_SYS}, {"role": "user", "content": fmt_usr(qi)}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            t1 = time.time()
            resp = generate(lm, tok, prompt=prompt, max_tokens=48, sampler=sampler, verbose=False)
            dts.append(time.time() - t1)
            obj = parse_json_obj(resp)
            if obj and all(x in obj for x in ("q0", "q1", "q2")):
                try:
                    preds60[p] = (bool(obj["q0"]), bool(obj["q1"]), int(obj["q2"]))
                    valid += 1
                except Exception:
                    preds60[p] = (None, None, None)
            else:
                preds60[p] = (None, None, None)
        del lm, tok; mx.clear_cache(); gc.collect()

    golds = [(gold_rows[i]["q0"], gold_rows[i]["q1"], gold_rows[i]["q2"]) for i in idxs60]
    y0g, y1g, y2g = zip(*golds)
    y0p = [p[0] for p in preds60]; y1p = [p[1] for p in preds60]; y2p = [p[2] for p in preds60]
    res = {
        "n": len(idxs60), "valid": valid, "adapter_mb": round(adapter_mb, 2),
        "total_train_s": round(total_train_s, 1),
        "q0_acc": float(np.mean([a == b for a, b in zip(y0g, y0p)])),
        "q0_mf1": macro_f1(y0g, [False if x is None else x for x in y0p], [False, True]),
        "q1_acc": float(np.mean([a == b for a, b in zip(y1g, y1p)])),
        "q1_mf1": macro_f1(y1g, [False if x is None else x for x in y1p], [False, True]),
        "q2_acc": float(np.mean([a == b for a, b in zip(y2g, y2p)])),
        "q2_mf1": macro_f1(y2g, [-1 if x is None else x for x in y2p], [0, 1, 2, 3]),
        "avg_ms": float(1000.0 * np.mean(dts)),
    }
    print(f"  LoRA MDCR OOF n=60 | valid={valid}/60 | q0={100*res['q0_acc']:.1f}% ({res['q0_mf1']:.3f}) | q1={100*res['q1_acc']:.1f}% ({res['q1_mf1']:.3f}) | q2={100*res['q2_acc']:.1f}% ({res['q2_mf1']:.3f}) | {res['avg_ms']:.0f}ms | {res['adapter_mb']}MB", flush=True)
    json.dump(res, open(PARTS_DIR / "lora_mdcr_n60.json", "w"), indent=2)


def merge_parts():
    out = {}
    for fn, key in [
        ("linear_cost.json", "linear_and_cost"),
        ("symbcot_n60.json", "symbcot_n60"),
        ("lora_cqa.json", "lora_cqa"),
        ("lora_mdcr_n60.json", "lora_mdcr_n60"),
    ]:
        p = PARTS_DIR / fn
        if p.exists():
            out[key] = json.load(open(p))
    out_p = RESULTS_DIR / "gate6c_baselines_summary.json"
    json.dump(out, open(out_p, "w"), indent=2)
    print(f"Merged {list(out.keys())} -> {out_p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["linear_cost", "symbcot", "lora_cqa", "lora_mdcr", "merge"], required=True)
    args = ap.parse_args()
    if args.part == "linear_cost": run_linear_and_cost()
    elif args.part == "symbcot": run_symbcot()
    elif args.part == "lora_cqa": run_lora_cqa()
    elif args.part == "lora_mdcr": run_lora_mdcr()
    elif args.part == "merge": merge_parts()


if __name__ == "__main__":
    main()
