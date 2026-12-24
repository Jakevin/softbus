"""Gate 6B-v2: Question-Outcome {N, Y, U} Organ 1 + Organ 2 + Organ 3 on ConditionalQA.

Fixes the semantic mismatch discovered in Gate 6B (clause_ftu):
  UK government clauses describe rules/outcomes, not standalone applicant predicates,
  so zero-shot clause-satisfaction T/F/U collapsed to 0.7% F (M-F1=0.289).
Here Organ 1 (exact token-LCP KV prefix cache over Scenario + Question) answers
THE QUESTION directly given each contextualized clause c_i:
  Y = Using this policy clause, the answer to the user's question is clearly YES.
  N = Using this policy clause, the answer to the user's question is clearly NO.
  U = This clause alone leaves the answer UNKNOWN, conditional on unmentioned details, or unrelated.

Preserves Gate 6B (clause_ftu) metrics under `ablation_clause_ftu` in gate6b_cqa_unified_summary.json.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm import load as lm_load
from mlx_lm.models.cache import make_prompt_cache

ROOT = Path("/Volumes/1Tb/projects/durit-cartridge-verifier")
sys.path.insert(0, str(ROOT / "scripts"))

from exp_gate0_e2e import macro_f1
from exp_gate0_v2_calibrated import pick_single_token_id
from exp_gate1_conditionalqa import bm25_topk, gold_label_4way, strip_html
from exp_gate3a_cqa_atomic import AtomicClauseHead, LBLS, L2I
from exp_gate3b_mdcr_full517 import bootstrap_ci, exact_mcnemar_p
from exp_gate4c_cqa_upgrade import (
    CqaSharedHead,
    build_contextualized_chunks,
    is_decision,
    is_wh_question,
    rrf_top_k,
)
from exp_gate6b_cqa_unified_softbus import (
    extract_organ3_energy_features,
    fit_logreg_energy,
    pred_logreg_energy,
    eval_row,
)

DATA_DIR = ROOT / "data" / "conditionalqa"
RESULTS_DIR = ROOT / "results"
CACHE_CTX_EMB = ROOT / "data" / "cqa_ctx_embs.npz"
CACHE_CROSS = ROOT / "data" / "cqa_cross17b_h.npz"
CACHE_FTU = ROOT / "data" / "cqa_organ1_clause_ftu.npz"
CACHE_YNU = ROOT / "data" / "cqa_organ1_clause_ynu.npz"
OUT_PATH = RESULTS_DIR / "gate6b_cqa_unified_summary.json"
QWEN17B = "/Volumes/1Tb/models/Qwen3-1.7B"

YNU_SYS = (
    "Given a user's scenario, their yes/no question, and ONE UK government policy clause, "
    "reply with EXACTLY ONE letter:\n"
    "Y = Using this policy clause, the answer to the user's question is clearly YES.\n"
    "N = Using this policy clause, the answer to the user's question is clearly NO.\n"
    "U = This clause alone leaves the answer UNKNOWN, conditional on unmentioned details, or is unrelated."
)


def score_clauses_ynu_lcp_kv(model, tok, scenario: str, question: str, clauses: list[str], id_N: int, id_Y: int, id_U: int):
    full_ids = []
    for ct in clauses:
        ct_trim = ct[:520]
        msgs = [
            {"role": "system", "content": YNU_SYS},
            {"role": "user", "content": f"Scenario: {scenario}\nQuestion: {question}\n\nPolicy clause: {ct_trim}\n\nAnswer (Y, N, or U):"},
        ]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full_ids.append(tok.encode(txt))

    if len(full_ids) == 1:
        logits = model(mx.array([full_ids[0]], dtype=mx.int32))[0, -1, :].astype(mx.float32)
        p = mx.softmax(mx.stack([logits[id_N], logits[id_Y], logits[id_U]]), axis=-1)
        mx.eval(p)
        return np.array([np.array(p, dtype=np.float32)], dtype=np.float32)

    lcp = 0
    min_len = min(len(s) for s in full_ids)
    while lcp < min_len and all(s[lcp] == full_ids[0][lcp] for s in full_ids):
        lcp += 1

    cache = make_prompt_cache(model)
    _ = model(mx.array([full_ids[0][:lcp]], dtype=mx.int32), cache=cache)
    mx.eval([c.keys for c in cache if c.keys is not None] + [c.values for c in cache if c.values is not None])
    pre_len = cache[0].offset

    probs_out = []
    for seq in full_ids:
        for c in cache:
            c.offset = pre_len
        suf_ids = seq[lcp:]
        logits = model(mx.array([suf_ids], dtype=mx.int32), cache=cache)[0, -1, :].astype(mx.float32)
        p = mx.softmax(mx.stack([logits[id_N], logits[id_Y], logits[id_U]]), axis=-1)
        mx.eval(p)
        probs_out.append(np.array(p, dtype=np.float32))
    return np.stack(probs_out, axis=0)


def main():
    t_all = time.time()
    prev_ftu = json.load(open(OUT_PATH)) if OUT_PATH.exists() else None
    o1_ftu = np.load(CACHE_FTU, allow_pickle=True)
    tr_sub_pos = o1_ftu["tr_sub_pos"].tolist()

    docs = json.load(open(DATA_DIR / "documents.json"))
    train = json.load(open(DATA_DIR / "train.json"))
    dev = json.load(open(DATA_DIR / "dev.json"))
    url2doc = {d["url"]: d for d in docs}
    tr_urls = {x["url"] for x in train}
    dv_urls = {x["url"] for x in dev}
    assert len(tr_urls & dv_urls) == 0

    tr_dec_idx = [i for i, x in enumerate(train) if is_decision(x)]
    tr_dec = [train[i] for i in tr_dec_idx]
    dv_dec = [x for x in dev if is_decision(x)]
    dv_as153_mask = np.array([not is_wh_question(x["question"]) for x in dv_dec], dtype=bool)
    y_tr_all = np.array([L2I[gold_label_4way(x)] for x in tr_dec], np.int32)
    y_dv = np.array([L2I[gold_label_4way(x)] for x in dv_dec], np.int32)

    urls_used = sorted(tr_urls | dv_urls)
    doc_ctx_chunks = {u: build_contextualized_chunks(url2doc[u]) for u in urls_used}
    uniq_ctx = sorted({ctx for u in urls_used for _, ctx in doc_ctx_chunks[u]})
    ctx2i = {c: i for i, c in enumerate(uniq_ctx)}

    cd = np.load(CACHE_CTX_EMB)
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
            co_set = {strip_html(e) for a in x.get("answers", []) for e in a[1]} if not x.get("not_answerable") else set()
            top = rrf_top_k(bm_ord[:60], dn_ord[:60], k=k, c=20.0)
            seen = set(); cl = []
            for idx in top:
                raw, ctx = pairs[idx]
                if ctx not in seen:
                    seen.add(ctx)
                    cl.append((idx, raw, ctx, int(raw in ev_set or raw in co_set), int(raw in co_set)))
            if not is_dev:
                for idx, (raw, ctx) in enumerate(pairs):
                    if (raw in ev_set or raw in co_set) and ctx not in seen:
                        seen.add(ctx)
                        cl.append((idx, raw, ctx, 1, int(raw in co_set)))
            cands.append(cl)
        return cands

    tr_cl = build_cands(train, q_tr_e, is_dev=False, k=16)
    dv_cl = build_cands(dv_dec, q_dv_e, is_dev=True, k=24)

    def flatten(cands):
        qi, ci, ye, yc, sl = [], [], [], [], []
        pos = 0
        for i, cl in enumerate(cands):
            for _, _, ctx, e_, c_ in cl:
                qi.append(i); ci.append(ctx2i[ctx]); ye.append(e_); yc.append(c_)
            sl.append((pos, pos + len(cl))); pos += len(cl)
        return np.array(qi, np.int32), np.array(ci, np.int32), np.array(ye, np.float32), np.array(yc, np.float32), sl

    tr_qi, tr_ci, tr_ye, tr_yc, tr_sl = flatten(tr_cl)
    dv_qi, dv_ci, dv_ye, dv_yc, dv_sl = flatten(dv_cl)
    rng = np.random.default_rng(2026)
    url2f = {u: int(i % 5) for i, u in enumerate(rng.permutation(sorted(tr_urls)))}
    tr_pf = np.array([url2f[x["url"]] for x in train], np.int32)[tr_qi]

    oof_ev = np.zeros(len(tr_qi), np.float32); oof_co = np.zeros(len(tr_qi), np.float32)
    dv_ev = np.zeros(len(dv_qi), np.float32); dv_co = np.zeros(len(dv_qi), np.float32)
    for f in range(5):
        tm = tr_pf != f; vm = tr_pf == f
        mx.random.seed(300 + f); np.random.seed(300 + f)
        m = AtomicClauseHead(d=1024, h=192, drop=0.30)
        pw_e = float((tm.sum() - tr_ye[tm].sum()) / max(1.0, tr_ye[tm].sum()))
        pw_c = min(15.0, float((tm.sum() - tr_yc[tm].sum()) / max(1.0, tr_yc[tm].sum())))
        def loss_fn(mod, qb, cb, yeb, ycb):
            le, lc = mod(qb, cb, training=True)
            return mx.mean(nn.losses.binary_cross_entropy(le, yeb, with_logits=True, reduction="none") * mx.where(yeb > 0.5, pw_e, 1.0)) + 1.2 * mx.mean(nn.losses.binary_cross_entropy(lc, ycb, with_logits=True, reduction="none") * mx.where(ycb > 0.5, pw_c, 1.0))
        opt = optim.AdamW(learning_rate=1e-3, weight_decay=2e-2)
        lg = nn.value_and_grad(m, loss_fn)
        idx_t = np.where(tm)[0]
        for _ in range(22):
            perm = np.random.permutation(idx_t)
            for s in range(0, len(perm), 256):
                b = perm[s:s + 256]
                _, gr = lg(m, mx.array(q_tr_e[tr_qi[b]]), mx.array(ch_e[tr_ci[b]]), mx.array(tr_ye[b]), mx.array(tr_yc[b]))
                opt.update(m, gr); mx.eval(m.parameters(), opt.state)
        def pred_head(qm, qi, ci):
            pe, pc = [], []
            for s in range(0, len(qi), 1024):
                le, lc = m(mx.array(qm[qi[s:s+1024]]), mx.array(ch_e[ci[s:s+1024]]))
                ee, cc = mx.sigmoid(le), mx.sigmoid(lc); mx.eval(ee, cc)
                pe.append(np.array(ee, np.float32)); pc.append(np.array(cc, np.float32))
            return np.concatenate(pe), np.concatenate(pc)
        oof_ev[vm], oof_co[vm] = pred_head(q_tr_e, tr_qi[vm], tr_ci[vm])
        pe_d, pc_d = pred_head(q_dv_e, dv_qi, dv_ci)
        dv_ev += pe_d / 5.0; dv_co += pc_d / 5.0

    def pick_top10(cands, slices, pe_all, pc_all, idx_list):
        texts_out, pe_out, pc_out = [], [], []
        for idx in idx_list:
            cl = cands[idx]; s, e = slices[idx]
            ev_ord = np.argsort(-pe_all[s:e]).tolist()
            co_ord = np.argsort(-pc_all[s:e]).tolist()
            picked = []; ps = set()
            for ci in ev_ord[:8]:
                if ci not in ps and len(picked) < 10:
                    picked.append(ci); ps.add(ci)
            for ci in co_ord[:4]:
                if ci not in ps:
                    if len(picked) < 10:
                        picked.append(ci); ps.add(ci)
                    else:
                        for pos in range(len(picked) - 1, 5, -1):
                            if picked[pos] not in co_ord[:4]:
                                ps.remove(picked[pos]); picked[pos] = ci; ps.add(ci); break
            chosen = sorted(picked, key=lambda li: cl[li][0])
            texts_out.append([cl[li][2] for li in chosen])
            pe_out.append([float(pe_all[s + li]) for li in chosen])
            pc_out.append([float(pc_all[s + li]) for li in chosen])
        return texts_out, pe_out, pc_out

    tr_top10_txt, tr_top10_pe, tr_top10_pc = pick_top10(tr_cl, tr_sl, oof_ev, oof_co, [tr_dec_idx[i] for i in tr_sub_pos])
    dv_top10_txt, dv_top10_pe, dv_top10_pc = pick_top10(dv_cl, dv_sl, dv_ev, dv_co, list(range(len(dv_dec))))

    # === Organ 1 (YNU Question-Outcome Prompt, exact token-LCP KV prefix cache) ===
    print(f"Loading {QWEN17B} for ConditionalQA Organ-1 Question-Outcome Y/N/U ({len(tr_sub_pos)} train + {len(dv_dec)} dev)...", flush=True)
    lm, ltok = lm_load(QWEN17B)
    id_N = pick_single_token_id(ltok, "N")
    id_Y = pick_single_token_id(ltok, "Y")
    id_U = pick_single_token_id(ltok, "U")
    _ = score_clauses_ynu_lcp_kv(lm, ltok, dv_dec[0]["scenario"], dv_dec[0]["question"], dv_top10_txt[0][:2], id_N, id_Y, id_U)

    tr_ynu = []
    t0 = time.time()
    for k, pos in enumerate(tr_sub_pos):
        x = tr_dec[pos]
        tr_ynu.append(score_clauses_ynu_lcp_kv(lm, ltok, x["scenario"], x["question"], tr_top10_txt[k], id_N, id_Y, id_U))
        if (k + 1) % 60 == 0 or k + 1 == len(tr_sub_pos):
            print(f"  [Organ-1 YNU train] {k+1}/{len(tr_sub_pos)} ({1000*(time.time()-t0)/(k+1):.0f} ms/item)", flush=True)

    dv_ynu = []
    t1 = time.time()
    for k, x in enumerate(dv_dec):
        dv_ynu.append(score_clauses_ynu_lcp_kv(lm, ltok, x["scenario"], x["question"], dv_top10_txt[k], id_N, id_Y, id_U))
        if (k + 1) % 40 == 0 or k + 1 == len(dv_dec):
            print(f"  [Organ-1 YNU dev] {k+1}/{len(dv_dec)} ({1000*(time.time()-t1)/(k+1):.0f} ms/item)", flush=True)
    dv_ynu_ms = 1000.0 * (time.time() - t1) / len(dv_dec)
    np.savez(CACHE_YNU, tr_sub_pos=np.array(tr_sub_pos, np.int32), tr_ynu=np.array(tr_ynu, dtype=object), dv_ynu=np.array(dv_ynu, dtype=object), dv_ynu_ms=dv_ynu_ms)
    del lm, ltok; mx.clear_cache()

    # Diagnostic print of Y/N/U distribution!
    dv_cat = np.concatenate(dv_ynu, axis=0)
    print(f"\nYNU clause distribution (dev): mean[N,Y,U]={dv_cat.mean(0).round(3)}, argmax_counts={np.bincount(dv_cat.argmax(1), minlength=3)}")
    diag_by_cls = {}
    for lbl in ["YES", "NO", "COND", "NA"]:
        sub = [dv_ynu[i] for i, x in enumerate(dv_dec) if gold_label_4way(x) == lbl]
        arr_m = np.stack([a.mean(0) for a in sub]).mean(0).round(3)
        arr_x = np.stack([a.max(0) for a in sub]).mean(0).round(3)
        print(f"  Gold={lbl:4s} (n={len(sub):2d}) | mean_NYU={arr_m} | max_NYU={arr_x}")
        diag_by_cls[lbl] = {"mean_nyu": arr_m.tolist(), "max_nyu": arr_x.tolist()}

    # Organ 3 Soft-Energy over [N, Y, U] (reusing exact feature builder — col0=F/N, col1=T/Y, col2=U!)
    X_tr_e = extract_organ3_energy_features(tr_ynu, tr_top10_pe, tr_top10_pc)
    X_dv_e = extract_organ3_energy_features(dv_ynu, dv_top10_pe, dv_top10_pc)
    y_tr_sub = y_tr_all[tr_sub_pos]

    W_u, b_u, mu_u, sd_u = fit_logreg_energy(X_tr_e, y_tr_sub, cw=(1.0, 1.0, 1.0, 1.0), l2=1.0)
    p_unwt_dv = pred_logreg_energy(X_dv_e, W_u, b_u, mu_u, sd_u)
    W_b, b_b, mu_b, sd_b = fit_logreg_energy(X_tr_e, y_tr_sub, cw=(1.0, 1.1, 1.6, 2.2), l2=1.0)
    p_bal_dv = pred_logreg_energy(X_dv_e, W_b, b_b, mu_b, sd_b)

    # Train-URL OOF alpha selection for fusion with CqaSharedHead (no_meta bal)
    demo_cache = np.load(RESULTS_DIR / "demo_cache_preds.npz")
    p_shared_dv = demo_cache["cqa_dv_probs_nometa_bal"].astype(np.float64)
    xd = np.load(CACHE_CROSS)
    h_tr = xd["h_tr"].astype(np.float32); cross_ms = float(xd["dv_cross_ms"])

    tr_sub_urls = [tr_dec[p]["url"] for p in tr_sub_pos]
    url2f_s = {u: int(i % 5) for i, u in enumerate(np.random.default_rng(77).permutation(sorted(set(tr_sub_urls))))}
    p_org3_tr_oof = np.zeros((len(tr_sub_pos), 4), dtype=np.float64)
    p_sh_tr_oof = np.zeros((len(tr_sub_pos), 4), dtype=np.float64)
    for f in range(5):
        va_l = np.array([url2f_s[u] == f for u in tr_sub_urls])
        Wf, bf, muf, sdf = fit_logreg_energy(X_tr_e[~va_l], y_tr_sub[~va_l], cw=(1.0, 1.1, 1.6, 2.2), l2=1.0)
        p_org3_tr_oof[va_l] = pred_logreg_energy(X_tr_e[va_l], Wf, bf, muf, sdf)
        held_u = {tr_sub_urls[i] for i in np.where(va_l)[0]}
        tm = np.array([x["url"] not in held_u for x in tr_dec])
        mx.random.seed(11 + f); np.random.seed(11 + f)
        mod = CqaSharedHead(d_cross=h_tr.shape[1], d_meta=10, h=256, use_meta=False, drop=0.35)
        cw_mx = mx.array(np.array([1.0, 1.1, 1.6, 2.2], dtype=np.float32))
        yc_t = (y_tr_all == 2).astype(np.float32); yn_t = (y_tr_all == 3).astype(np.float32)
        yy_t = (y_tr_all == 0).astype(np.float32); ym_t = (y_tr_all != 3).astype(np.float32)
        def lfn(m, hb, y4, yc, yn, yy, ym):
            l4, lc, ln_, ly = m(hb, None, training=True)
            return (mx.mean(nn.losses.cross_entropy(l4, y4, reduction="none") * cw_mx[y4])
                    + 0.5 * mx.mean(nn.losses.binary_cross_entropy(lc, yc, with_logits=True, reduction="none") * mx.where(yc > 0.5, 4.0, 1.0))
                    + 0.5 * mx.mean(nn.losses.binary_cross_entropy(ln_, yn, with_logits=True, reduction="none") * mx.where(yn > 0.5, 8.0, 1.0))
                    + 0.4 * mx.sum(nn.losses.binary_cross_entropy(ly, yy, with_logits=True, reduction="none") * ym) / mx.maximum(mx.sum(ym), 1.0))
        opt = optim.AdamW(learning_rate=6e-4, weight_decay=3e-2)
        lg = nn.value_and_grad(mod, lfn)
        idx_tm = np.where(tm)[0]
        for _ in range(30):
            perm = np.random.permutation(idx_tm)
            for s in range(0, len(perm), 64):
                b = perm[s:s + 64]
                _, gr = lg(mod, mx.array(h_tr[b]), mx.array(y_tr_all[b]), mx.array(yc_t[b]), mx.array(yn_t[b]), mx.array(yy_t[b]), mx.array(ym_t[b]))
                opt.update(mod, gr); mx.eval(mod.parameters(), opt.state)
        va_idx = [tr_sub_pos[i] for i in np.where(va_l)[0]]
        l4, _, _, _ = mod(mx.array(h_tr[va_idx]), None, training=False)
        pp = mx.softmax(l4, axis=-1); mx.eval(pp)
        p_sh_tr_oof[va_l] = np.array(pp, np.float64)

    g_tr_sub = [LBLS[int(i)] for i in y_tr_sub]
    best_a, best_mf = 0.0, -1.0
    for a in np.linspace(0.0, 1.0, 21):
        pm = a * p_org3_tr_oof + (1.0 - a) * p_sh_tr_oof
        mf = macro_f1(g_tr_sub, [LBLS[int(i)] for i in pm.argmax(1)], LBLS)
        if mf > best_mf:
            best_mf = mf; best_a = float(a)
    print(f"YNU fusion alpha={best_a:.2f} (train-URL OOF M-F1={best_mf:.3f}) | YNU-only OOF M-F1={macro_f1(g_tr_sub, [LBLS[int(i)] for i in p_org3_tr_oof.argmax(1)], LBLS):.3f}")

    p_fused_dv = best_a * p_bal_dv + (1.0 - best_a) * p_shared_dv
    dir_d = json.load(open(RESULTS_DIR / "gate4c_direct_preds.json"))
    dir_157 = dir_d["preds"]
    dir_153 = [p for p, m in zip(dir_157, dv_as153_mask) if m]
    dir_ms = float(dir_d["avg_ms"])

    print("\n=== Gate 6B-v2 (YNU) ConditionalQA n=157 ===")
    r157 = {
        "direct_full": eval_row("Qwen3-1.7B Direct Full (n=157)", y_dv, np.eye(4)[[L2I[p] for p in dir_157]], dir_157, dir_ms),
        "softbus_ynu_unwt": eval_row("SoftBus-YNU Org1+2+3 unwt", y_dv, p_unwt_dv, dir_157, dv_ynu_ms),
        "softbus_ynu_bal": eval_row("SoftBus-YNU Org1+2+3 bal", y_dv, p_bal_dv, dir_157, dv_ynu_ms),
        "cqa_shared_nometa_bal": eval_row("CQA-Shared (no_meta bal)", y_dv, p_shared_dv, dir_157, cross_ms),
        "softbus_ynu_fused": eval_row(f"SoftBus-YNU+Cross (a={best_a:.2f})", y_dv, p_fused_dv, dir_157, dv_ynu_ms + cross_ms),
    }

    print("\n=== Gate 6B-v2 (YNU) ConditionalQA Anti-Shortcut n=153 ===")
    y_153 = y_dv[dv_as153_mask]
    r153 = {
        "direct_full": eval_row("Qwen3-1.7B Direct Full (n=153)", y_153, np.eye(4)[[L2I[p] for p in dir_153]], dir_153, dir_ms),
        "softbus_ynu_unwt": eval_row("SoftBus-YNU Org1+2+3 unwt", y_153, p_unwt_dv[dv_as153_mask], dir_153, dv_ynu_ms),
        "softbus_ynu_bal": eval_row("SoftBus-YNU Org1+2+3 bal", y_153, p_bal_dv[dv_as153_mask], dir_153, dv_ynu_ms),
        "cqa_shared_nometa_bal": eval_row("CQA-Shared (no_meta bal)", y_153, p_shared_dv[dv_as153_mask], dir_153, cross_ms),
        "softbus_ynu_fused": eval_row(f"SoftBus-YNU+Cross (a={best_a:.2f})", y_153, p_fused_dv[dv_as153_mask], dir_153, dv_ynu_ms + cross_ms),
    }

    out = {
        "runtime_s": round(time.time() - t_all, 1),
        "n_train_organ1": len(tr_sub_pos),
        "dv_ynu_lcp_ms": dv_ynu_ms,
        "dv_cross_ms": cross_ms,
        "direct_ms": dir_ms,
        "fusion_alpha_train_oof": best_a,
        "ynu_clause_mean": dv_cat.mean(0).tolist(),
        "ynu_clause_argmax_counts": np.bincount(dv_cat.argmax(1), minlength=3).tolist(),
        "ynu_diag_by_gold": diag_by_cls,
        "results_157": r157,
        "results_153": r153,
        "ablation_clause_ftu": prev_ftu,
    }
    json.dump(out, open(OUT_PATH, "w"), indent=2)
    print(f"\nSaved {OUT_PATH} (including ablation_clause_ftu) in {time.time()-t_all:.1f}s")


if __name__ == "__main__":
    main()
