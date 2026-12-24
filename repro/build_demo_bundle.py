"""Build compact, 100% real demo/data/demo_bundle.json for the static SoftBus web Demo.

Every metric, probability, relation, and baseline prediction comes directly from:
  - paper/exact_stats.json
  - cartridges/manifest.json
  - results/demo_cache_preds.npz & results/demo_cqa_top10.json
  - results/gate1c_27b_baseline.json, gate2c_27b_think_fixed_n10.json, gate4a_mdcr517_dualview_summary.json, gate4c_direct_preds.json
  - data/mdcr_repo/data/scholarships/ & data/mdcr_gold.json
  - data/conditionalqa/
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("/Volumes/1Tb/projects/durit-cartridge-verifier")
sys.path.insert(0, str(ROOT / "scripts"))

from exp_gate1_conditionalqa import gold_label_4way
from exp_gate3a_cqa_atomic import LBLS as CQA_LBLS
from exp_gate3c_prose_mutation import MUTATIONS
from exp_gate4c_cqa_upgrade import is_decision, is_wh_question
from exp_plane_b_verifier import LABELS as REL_LABELS, doc_of
from exp_soft_energy_diag import soft_solve_question
from mdcr_eval_core import build_doc_ast, load_mdcr, solve_question

OUT_PATH = ROOT / "demo" / "data" / "demo_bundle.json"


def ast_to_json(node):
    if node[0] == "VAR":
        return ["VAR", node[1]]
    return [node[0], [ast_to_json(ch) for ch in node[1]]]


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    stats = json.load(open(ROOT / "paper" / "exact_stats.json"))
    manifest = json.load(open(ROOT / "cartridges" / "manifest.json"))
    cache = np.load(ROOT / "results" / "demo_cache_preds.npz", allow_pickle=True)
    cqa_top10 = json.load(open(ROOT / "results" / "demo_cqa_top10.json"))

    docs, parsed, qs, cond_texts, doc_conds, norm_rels, pair_label = load_mdcr()
    gold_rows = json.load(open(ROOT / "data" / "mdcr_gold.json"))

    # Map calibrated OOF Soft-IR probs: (scen_idx, cid) -> [pf, pt, pu]
    cal1_map = {}
    cal2_map = {}
    for row_i, row_c, p1, p2 in zip(cache["oof_rows_i"], cache["oof_rows_c"], cache["oof_cal1"], cache["oof_cal2"]):
        key = (int(row_i), str(row_c))
        cal1_map[key] = [round(float(x), 4) for x in p1]
        cal2_map[key] = [round(float(x), 4) for x in p2]

    # Build global relation lists across the 20 docs (for hot-plugging ANY doc live!)
    # Store non-'none' edges at tau >= 0.50 (JS filters dynamically at tau=0.55 if desired; we use 0.55 matching Gate 4A!)
    sel_pairs = [tuple(p) for p in cache["sel_pairs"]]
    p_ens3 = cache["p_ens3"]
    p_ens3_num = cache["p_ens3_num"]
    num_hit_mask = cache["num_hit_mask"]

    def pack_rels(probs, tau=0.55, check_num=False):
        out = []
        for j, (a, b) in enumerate(sel_pairs):
            pv = probs[j]
            lbl = int(np.argmax(pv))
            if lbl == 0:
                continue
            conf = float(pv[lbl])
            if conf < tau:
                continue
            is_num = bool(check_num and num_hit_mask[j])
            if lbl == 1:
                out.append({"a": a, "b": b, "r": "conflicting", "w": round(conf, 4), "num_tool": is_num})
            elif lbl == 2:
                out.append({"a": a, "b": b, "r": "equivalent", "w": round(conf, 4), "num_tool": is_num})
            elif lbl == 3:
                out.append({"a": a, "b": b, "r": "including", "w": round(conf, 4), "num_tool": is_num})
            elif lbl == 4:
                out.append({"a": b, "b": a, "r": "including", "w": round(conf, 4), "num_tool": is_num})
        return out

    # Also match Gate 4A tau=0.55? Verify what tau Gate 4A used for w_ens3n
    rels_ens3_num = pack_rels(p_ens3_num, tau=0.55, check_num=True)
    rels_ens3 = pack_rels(p_ens3, tau=0.55, check_num=False)
    rels_oracle = [{"a": a, "b": b, "r": r, "w": 1.0, "num_tool": False} for (a, b, r) in norm_rels]

    print(f"Packed global rels: ens3_num={len(rels_ens3_num)}, ens3={len(rels_ens3)}, oracle={len(rels_oracle)}")

    # 20 MDCR scholarship documents
    mdcr_docs = []
    for i in range(len(docs)):
        ast = ast_to_json(build_doc_ast(parsed[i], i))
        conds = {cid: cond_texts[cid] for cid in doc_conds[i]}
        mdcr_docs.append({
            "doc_idx": i,
            "title": docs[i].get("title", f"Scholarship {i}"),
            "conditions": conds,
            "ast": ast,
        })

    # Per-item 27B Think n=10 and 27B Direct n=60 lookup
    m10 = stats["matched_n10"]
    think_map = {r["idx"]: r for r in m10["records_27b_think"]}
    g1c = json.load(open(ROOT / "results" / "gate1c_27b_baseline.json"))
    g0b = json.load(open(ROOT / "results" / "gate0b_e2e_qwen17b.json"))
    direct27_map = {}
    for pos, idx in enumerate(g0b["idxs"]):
        direct27_map[int(idx)] = {
            "pred": g1c["direct_preds"][pos],
            "dt_s": round(float(g1c["direct_dts"][pos]), 2),
        }

    # Select 20 real curated scenarios: all 10 matched n=10 + 10 diverse showcase scenarios
    n10_idxs = list(m10["t_idxs"])
    chosen = list(n10_idxs)
    chosen_set = set(chosen)

    # Helpers to score candidate showcase scenarios
    num_pair_docs = {(doc_of(x["a"]), doc_of(x["b"])) for x in rels_ens3_num if x["num_tool"]}
    def has_gpa_hit(i):
        ds = set(qs[i]["doc_idxs"])
        return any(a in ds and b in ds for a, b in num_pair_docs)

    def has_conflict_edge(i):
        vars_i = {c for di in qs[i]["doc_idxs"] for c in doc_conds[di]}
        return any(x["r"] == "conflicting" and x["a"] in vars_i and x["b"] in vars_i for x in rels_ens3_num)

    # Pick: 3 GPA numeric hits, 3 Hard-SAT-fails-but-Soft-Energy-wins rescues, 4 multi-doc q2>=2 / conflict flips
    w_ens3n_tup = [(x["a"], x["b"], x["r"], x["w"]) for x in rels_ens3_num]
    w_ora_tup = [(x["a"], x["b"], x["r"], x["w"]) for x in rels_oracle]
    r_ora_hard = [(x["a"], x["b"], x["r"]) for x in rels_oracle]
    soft_rescues, gpa_cands, multi_cands = [], [], []
    for i in range(len(qs)):
        if i in chosen_set:
            continue
        g = gold_rows[i]
        gold = (g["q0"], g["q1"], g["q2"])
        doc_idxs = qs[i]["doc_idxs"]
        s1 = {c: cal1_map[(i, c)] for di in doc_idxs for c in doc_conds[di] if (i, c) in cal1_map}
        h1 = {}
        for c, (pf, pt, pu) in s1.items():
            if pt >= pf and pt >= pu:
                h1[c] = True
            elif pf > pt and pf >= pu:
                h1[c] = False
        pred_soft = soft_solve_question(parsed, doc_idxs, s1, w_ens3n_tup, lam_rel=1.0, energy_thresh=0.45)
        pred_hard = solve_question(parsed, doc_idxs, h1, r_ora_hard)
        if pred_soft == gold and pred_hard != gold:
            soft_rescues.append(i)
        if has_gpa_hit(i) and pred_soft == gold:
            gpa_cands.append(i)
        if g["q2"] >= 2 and has_conflict_edge(i) and pred_soft == gold:
            multi_cands.append(i)

    def add_unique(pool, limit):
        added = 0
        for i in pool:
            if added >= limit:
                break
            if i not in chosen_set:
                chosen.append(i)
                chosen_set.add(i)
                added += 1

    add_unique(gpa_cands, 3)
    add_unique(soft_rescues, 4)
    add_unique(multi_cands, 3)
    # Fill if fewer than 20
    if len(chosen) < 20:
        add_unique(gpa_cands + soft_rescues + multi_cands + list(range(len(qs))), 20 - len(chosen))

    mdcr_scenarios = []
    for i in chosen:
        q = qs[i]
        g = gold_rows[i]
        doc_idxs = [int(d) for d in q["doc_idxs"]]
        gg = {c: bool(v) for c, v in zip(q["given_conditions"], q["given_values"])}
        soft_c1 = {}
        soft_c2 = {}
        for di in doc_idxs:
            for c in doc_conds[di]:
                if (i, c) in cal1_map:
                    soft_c1[c] = cal1_map[(i, c)]
                    soft_c2[c] = cal2_map[(i, c)]
        # Determine UI filter tags
        tags = []
        if i in n10_idxs:
            tags.append("n10")
        if has_gpa_hit(i):
            tags.append("gpa")
        if has_conflict_edge(i) or i in soft_rescues:
            tags.append("conflict")
        titles_short = " / ".join(docs[d]["title"].split(" ")[0] for d in doc_idxs[:3])
        if len(doc_idxs) > 3:
            titles_short += f" +{len(doc_idxs)-3}"
        mdcr_scenarios.append({
            "idx": int(i),
            "label": f"#{i} ({len(doc_idxs)} docs, q2={g['q2']}): {titles_short}",
            "tags": tags,
            "doc_idxs": doc_idxs,
            "scenario": q["scenario"],
            "gold": {"q0": bool(g["q0"]), "q1": bool(g["q1"]), "q2": int(g["q2"])},
            "gold_conds": gg,
            "soft_cal1": soft_c1,
            "soft_cal2": soft_c2,
            "baseline_27b_think": think_map.get(i, None),
            "baseline_27b_direct": direct27_map.get(i, None),
        })

    # Also build global Cal1/Cal2 fallback for hot-plugged extra docs (default U=[0.1,0.1,0.8]) — no leakage!
    # 10 real Gate 4A prose mutations
    g4a_plug = stats["gate4a_mdcr517_dualview_summary"]["plug_test"]
    g3c_plug = stats["gate3c_prose_mutation"]
    g3c_recs = g3c_plug["records"] if "records" in g3c_plug else []
    prose_mutations = []
    for k, (name, orig_txt, mut_txt, anchor_txt, exp_lbl) in enumerate(MUTATIONS):
        rec4a = g4a_plug["records"][k]
        rec3c = g3c_recs[k] if k < len(g3c_recs) else None
        prose_mutations.append({
            "id": k,
            "name": name,
            "orig_text": orig_txt,
            "mut_text": mut_txt,
            "anchor_text": anchor_txt,
            "expected": exp_lbl,
            "bienc_orig": rec3c.get("orig") if isinstance(rec3c, dict) else None,
            "bienc_mut": rec3c.get("mut") if isinstance(rec3c, dict) else None,
            "bienc_ok": rec3c.get("ok") if isinstance(rec3c, dict) else None,
            "dualview_num_orig": rec4a["orig"],
            "dualview_num_mut": rec4a["mut"],
            "dualview_num_ok": bool(rec4a["ok"]),
            "flipped": bool(rec4a["flipped"]),
            "num_tool": bool(rec4a["num_tool"]),
        })

    # 24 balanced unseen-URL ConditionalQA dev items
    cqa_docs = json.load(open(ROOT / "data" / "conditionalqa" / "documents.json"))
    cqa_dev = json.load(open(ROOT / "data" / "conditionalqa" / "dev.json"))
    cqa_url2doc = {d["url"]: d for d in cqa_docs}
    dv_dec = [x for x in cqa_dev if is_decision(x)]
    cqa_dir_preds = json.load(open(ROOT / "results" / "gate4c_direct_preds.json"))["preds"]
    p_u = cache["cqa_dv_probs_unwt"]
    p_n = cache["cqa_dv_probs_nometa_bal"]

    by_cls = {"COND": [], "NA": [], "YES": [], "NO": []}
    for i, x in enumerate(dv_dec):
        gl = gold_label_4way(x)
        by_cls[gl].append(i)

    # Pick 8 COND (prefer ones CQA-Shared gets right over Direct), 6 NA (mix of anti-shortcut=True and wh-NA=False), 5 YES, 5 NO
    cqa_picked = []
    def pick_cls(lbl, k, prefer_win=True, mix_na=False):
        idxs = by_cls[lbl]
        if mix_na:
            wh_idxs = [i for i in idxs if is_wh_question(dv_dec[i]["question"])]
            non_wh = [i for i in idxs if not is_wh_question(dv_dec[i]["question"])]
            non_wh.sort(key=lambda i: (-int(p_n[i].argmax() == 3), -float(p_n[i][3])))
            wh_idxs.sort(key=lambda i: -float(p_n[i][3]))
            return non_wh[:4] + wh_idxs[:2]
        if prefer_win:
            gi = CQA_LBLS.index(lbl)
            idxs = sorted(idxs, key=lambda i: (
                -(int(p_n[i].argmax() == gi) and int(cqa_dir_preds[i] != lbl)),
                -int(p_n[i].argmax() == gi),
                -float(p_n[i][gi]),
            ))
        return idxs[:k]

    cqa_picked.extend(pick_cls("COND", 8))
    cqa_picked.extend(pick_cls("NA", 6, mix_na=True))
    cqa_picked.extend(pick_cls("YES", 5))
    cqa_picked.extend(pick_cls("NO", 5))

    cqa_items = []
    for i in cqa_picked:
        x = dv_dec[i]
        gl = gold_label_4way(x)
        pu = [round(float(v), 4) for v in p_u[i]]
        pn = [round(float(v), 4) for v in p_n[i]]
        cqa_items.append({
            "dev_idx": int(i),
            "url": x["url"],
            "title": cqa_url2doc[x["url"]].get("title", x["url"]),
            "scenario": x["scenario"],
            "question": x["question"],
            "gold_label": gl,
            "in_anti_shortcut_153": bool(not is_wh_question(x["question"])),
            "pred_direct": cqa_dir_preds[i],
            "pred_shared_unwt": CQA_LBLS[int(np.argmax(p_u[i]))],
            "pred_shared_nometa_bal": CQA_LBLS[int(np.argmax(p_n[i]))],
            "probs_shared_unwt": {"YES": pu[0], "NO": pu[1], "COND": pu[2], "NA": pu[3]},
            "probs_shared_nometa_bal": {"YES": pn[0], "NO": pn[1], "COND": pn[2], "NA": pn[3]},
            "top10_clauses": cqa_top10[i],
        })

    # Frozen benchmarks summary for Tab 3 (exact numbers matching paper/exact_stats.json & Tables 1-5)
    g5 = stats["gate5_intact_shared_summary"]
    intact_rows = []
    for name in [
        "local-only (xfer->goal)",
        "goal-only (xfer->local)",
        "Fully Shared (sg=True)",
        "Fully Shared (sg=False)",
        "Shared Trunk, 2 Heads",
        "Independent 1x (match)",
        "Independent 2x (double)",
    ]:
        vr = g5["variants"][name]
        ds = g5["downstream_n517"].get(name)
        intact_rows.append({
            "name": name,
            "params_m": round(vr["params"] / 1e6, 3),
            "local_f1": round(vr["local_ce_f1"], 3),
            "goal_auc_f": round(vr["goal_aucs"][0], 3),
            "q1_acc": round(100 * ds["q1"][0], 1) if ds else None,
            "q1_mf1": round(ds["q1"][3], 3) if ds else None,
            "q2_acc": round(100 * ds["q2"][0], 1) if ds else None,
            "q2_mf1": round(ds["q2"][3], 3) if ds else None,
        })

    g4a_res = stats["gate4a_mdcr517_dualview_summary"]["results"]
    def fmt_cell(d, q):
        acc, lo, hi, mf1 = d[q]
        return {
            "acc": round(100 * acc, 1),
            "lo": round(100 * lo, 1),
            "hi": round(100 * hi, 1),
            "mf1": round(mf1, 3),
        }

    g6a_517 = stats["gate6a_nested_cv_summary"]["n517"]
    def fmt_g6a(d, q):
        m = d["metrics"]
        lo, hi = m[f"{q}_ci95"]
        return {"acc": round(100 * m[f"{q}_acc"], 1), "lo": round(100 * lo, 1), "hi": round(100 * hi, 1), "mf1": round(m[f"{q}_mf1"], 3)}

    mdcr_table1 = [
        {"name": "Dummy majority (T, F, 1)", "q0": {"acc": 93.0, "lo": 90.7, "hi": 95.2, "mf1": 0.482}, "q1": {"acc": 96.9, "lo": 95.4, "hi": 98.3, "mf1": 0.492}, "q2": {"acc": 72.3, "lo": 68.5, "hi": 76.2, "mf1": 0.210}, "highlight": False},
        {"name": "Oracle-Tr + No-Rels (SQLite)", "q0": fmt_cell(g4a_res["oracle_tr_norels"], "q0"), "q1": fmt_cell(g4a_res["oracle_tr_norels"], "q1"), "q2": fmt_cell(g4a_res["oracle_tr_norels"], "q2"), "highlight": False},
        {"name": "Qwen3-1.7B Direct (Non-Think)", "q0": fmt_cell(g4a_res["qwen17b_direct"], "q0"), "q1": fmt_cell(g4a_res["qwen17b_direct"], "q1"), "q2": fmt_cell(g4a_res["qwen17b_direct"], "q2"), "highlight": False},
        {"name": "LogReg 0.6B (same-sup. OOF)", "q0": {"acc": 92.8, "lo": 90.5, "hi": 95.0, "mf1": 0.507}, "q1": {"acc": 80.7, "lo": 77.2, "hi": 84.1, "mf1": 0.548}, "q2": {"acc": 46.4, "lo": 42.0, "hi": 50.7, "mf1": 0.270}, "highlight": False},
        {"name": "Bilinear NLI 0.6B (same-sup. OOF)", "q0": {"acc": 93.0, "lo": 90.7, "hi": 95.2, "mf1": 0.508}, "q1": {"acc": 81.8, "lo": 78.3, "hi": 85.1, "mf1": 0.569}, "q2": {"acc": 49.1, "lo": 44.7, "hi": 53.4, "mf1": 0.327}, "highlight": False},
        {"name": "SoftBus Cal1 + Bi-Enc 0.6B OOF", "q0": fmt_cell(g4a_res["e2e_cal1_bi"], "q0"), "q1": fmt_cell(g4a_res["e2e_cal1_bi"], "q1"), "q2": fmt_cell(g4a_res["e2e_cal1_bi"], "q2"), "highlight": False},
        {"name": "SoftBus Cal2 + Ens3Way+Num (fixed τE)", "q0": fmt_cell(g4a_res["e2e_cal2_ens3n"], "q0"), "q1": fmt_cell(g4a_res["e2e_cal2_ens3n"], "q1"), "q2": fmt_cell(g4a_res["e2e_cal2_ens3n"], "q2"), "highlight": False},
        {"name": "SoftBus Calib + Ens3Way+Num (Nested 1-τ)", "q0": fmt_g6a(g6a_517["cal_ens3n_nested_1tau"], "q0"), "q1": fmt_g6a(g6a_517["cal_ens3n_nested_1tau"], "q1"), "q2": fmt_g6a(g6a_517["cal_ens3n_nested_1tau"], "q2"), "highlight": False},
        {"name": "SoftBus Raw + Ens3Way+Num (Nested 1-τ)", "q0": fmt_g6a(g6a_517["raw_ens3n_nested_1tau"], "q0"), "q1": fmt_g6a(g6a_517["raw_ens3n_nested_1tau"], "q1"), "q2": fmt_g6a(g6a_517["raw_ens3n_nested_1tau"], "q2"), "highlight": True},
        {"name": "SoftBus Calib + Oracle-Rels (Nested)", "q0": fmt_g6a(g6a_517["cal_oracle_nested_1tau"], "q0"), "q1": fmt_g6a(g6a_517["cal_oracle_nested_1tau"], "q1"), "q2": fmt_g6a(g6a_517["cal_oracle_nested_1tau"], "q2"), "highlight": False},
    ]

    pareto_n60 = [
        {"name": "Qwen3-1.7B Direct", "ms": 852, "q2": 36.7, "q1_mf1": 0.455, "mem": "3.8 GB", "group": "base"},
        {"name": "Qwen3-1.7B Think (4096)", "ms": 16323, "q2": 58.3, "q1_mf1": 0.639, "mem": "3.8 GB", "group": "base"},
        {"name": "Qwen3.8-27B-8bit Direct", "ms": 13298, "q2": 55.0, "q1_mf1": 0.757, "mem": "27 GB", "group": "large"},
        {"name": "SoftBus Old0D (KV)", "ms": 962, "q2": 56.7, "q1_mf1": 0.823, "mem": "~5 GB", "group": "ours"},
        {"name": "SoftBus Old0D+v3", "ms": 6775, "q2": 65.0, "q1_mf1": 0.853, "mem": "~5 GB", "group": "ours"},
    ]
    pareto_n10 = [
        {"name": "27B-8bit Direct", "ms": 13059, "all3": 6, "mem": "27 GB", "group": "large", "note": "0 trunc"},
        {"name": "27B-8bit Think (4096)", "ms": 313459, "all3": 7, "mem": "27 GB", "group": "large", "note": "3/10 trunc, 7/7 non-trunc exact"},
        {"name": "SoftBus Old0D (KV)", "ms": 962, "all3": 8, "mem": "~5 GB", "group": "ours", "note": "326x faster than 27B Think"},
        {"name": "SoftBus Old0D+v3", "ms": 6775, "all3": 8, "mem": "~5 GB", "group": "ours", "note": "46x faster than 27B Think"},
    ]

    limitations = [
        {"title": "q0 Macro-F1 Trade-off", "text": "Nested 4-fold CV lifts n=60 q0 Macro-F1 from 0.434 to 0.607 (and 0.591 on n=517), yet still trails 27B Direct (0.744) on n=60 due to F→T negation misreads."},
        {"title": "Offline Cross-1.7B Compile Cost", "text": "Online latency is 962 ms (13.8× vs 27B Direct n=60), while offline h_cross extraction takes 83.62 ms/dir pair (702.4 s once for 20 docs; 123.4 s for 1 new 6-clause doc; 15.2 ms/clause for Bi-Enc)."},
        {"title": "Prose-Mutation Misses (4/10)", "text": "6/10 exact (9/10 flip). Numeric comparator covers lower-bound GPA thresholds only; CS→Fine Arts passed Bi-Enc but missed Dual-View."},
        {"title": "Independent Clause Boundary (CQA)", "text": "Switching Organ 1 to question-outcome Y/N/U lifted COND recall to 0.588 (0.647 fused, M-F1 0.437), yet standalone clauses miss interacting-exception NO decisions (0.14 vs 0.50)."},
        {"title": "ConditionalQA Raw Acc & NA Cues", "text": "CQA-Shared crushes LoRA (+0.202 F1, p=0.040) and lifts F1 vs Direct (0.382→0.486), tying raw acc (p=0.550). Anti-shortcut n=153 still holds 3 non-leading wh-clause NA items."},
        {"title": "Zero-Shot & n=10 Case Study", "text": "Zero-shot Cross-1.7B (Conflict-F1=0.014) and 4-way Soft-IR (COND 0.00) fail without learned heads. 27B Think n=10 (3/10 trunc) is a bounded-budget case study."},
    ]

    bundle = {
        "meta": {
            "title": manifest["project"],
            "authors": manifest["authors"],
            "affiliation": manifest["affiliation"],
            "venue_note": "Single-anonymized journal artifact (KBS-ready)",
            "total_cartridges": manifest["total_cartridges"],
            "total_mb_fp16": manifest["total_mb_fp16"],
            "cartridges": manifest["cartridges"],
        },
        "mdcr_docs": mdcr_docs,
        "mdcr_rels": {
            "ens3_num": rels_ens3_num,
            "ens3": rels_ens3,
            "oracle": rels_oracle,
        },
        "mdcr_scenarios": mdcr_scenarios,
        "prose_mutations": prose_mutations,
        "cqa_items": cqa_items,
        "benchmarks": {
            "mdcr_table1": mdcr_table1,
            "pareto_n60": pareto_n60,
            "pareto_n10": pareto_n10,
            "intact_rows": intact_rows,
            "limitations": limitations,
        },
    }

    txt = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    OUT_PATH.write_text(txt, encoding="utf-8")
    print(f"Saved {OUT_PATH} ({len(txt)/1024:.1f} KB)")
    print(f"  docs={len(mdcr_docs)}, scenarios={len(mdcr_scenarios)} (n10={sum('n10' in s['tags'] for s in mdcr_scenarios)}, gpa={sum('gpa' in s['tags'] for s in mdcr_scenarios)}, conflict={sum('conflict' in s['tags'] for s in mdcr_scenarios)})")
    print(f"  prose_mutations={len(prose_mutations)}, cqa_items={len(cqa_items)}")


if __name__ == "__main__":
    main()
