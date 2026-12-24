"""Pure-Python exact MDCR solver & diagnostic (no pyeda dependency).

Faithfully mirrors peterbaile/mdcr/solver.py semantics:
- Each document has atomic conditions c1..cK and an AND/OR boolean expression `all (and)`.
- Relations between atomic conditions are normalized to:
    (a, b, 'conflicting')  -> NOT (a AND b)
    (a, b, 'equivalent')   -> a == b
    (a, b, 'including')    -> b => a   (i.e. a includes b)
- Note: MDCR's official solver.py checks `populate_vals` propagation + `postprocess_output`
  conflict filtering. Here we ALSO implement an exact SAT solver over the boolean formula
  + all relation constraints (so equivalence/inclusion cycles and multi-hop chains are exact!).
"""
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MDCR_DIR = Path("/Volumes/1Tb/projects/durit-cartridge-verifier/data/mdcr_repo/data/scholarships")


def strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_mdcr(data_dir: Path = MDCR_DIR):
    docs = json.load(open(data_dir / "docs.json", encoding="utf-8"))
    parsed = json.load(open(data_dir / "parsed.json", encoding="utf-8"))
    qs = json.load(open(data_dir / "qs.json", encoding="utf-8"))
    rels_raw = json.load(open(data_dir / "rels.json", encoding="utf-8"))

    # Build clean condition text dictionary: "doc{i}-c{j}" -> str
    cond_texts: Dict[str, str] = {}
    doc_conds: Dict[int, List[str]] = {}
    for i, d in enumerate(parsed):
        doc_conds[i] = []
        for ck, val in d["conditions"].items():
            if not ck.startswith("c"):
                continue
            cid = f"doc{i}-{ck}"
            doc_conds[i].append(cid)
            if isinstance(val, str):
                cond_texts[cid] = strip_html(val)
            elif isinstance(val, int):
                cond_texts[cid] = strip_html(docs[i]["contents"][val])
            elif isinstance(val, list):
                cond_texts[cid] = " ".join(strip_html(docs[i]["contents"][idx]) for idx in val)
            else:
                cond_texts[cid] = str(val)

    # Normalize relations following mdcr_repo/utils.py
    # Store dict[(cid_a, cid_b)] = normalized rel
    # Also keep list of (a, b, rel) where rel in {'conflicting', 'equivalent', 'including'}
    norm_rels: List[Tuple[str, str, str]] = []
    pair_label: Dict[Tuple[str, str], str] = {}
    for pair_key, cmap in rels_raw.items():
        da, db = map(int, pair_key.split("-"))
        for ck, info in cmap.items():
            r = info.get("rel")
            if not r:
                continue
            ca, cb = ck.split("-")
            a = f"doc{da}-{ca}"
            b = f"doc{db}-{cb}"
            if r == "included":
                norm_rels.append((b, a, "including"))
                pair_label[(a, b)] = "included"
                pair_label[(b, a)] = "including"
            elif r == "including":
                norm_rels.append((a, b, "including"))
                pair_label[(a, b)] = "including"
                pair_label[(b, a)] = "included"
            elif r in ("conflicting", "equivalent"):
                norm_rels.append((a, b, r))
                pair_label[(a, b)] = r
                pair_label[(b, a)] = r
            else:
                # e.g. 'choose one', 'potentially conflicting'
                pair_label[(a, b)] = r
                pair_label[(b, a)] = r

    return docs, parsed, qs, cond_texts, doc_conds, norm_rels, pair_label


def build_doc_ast(parsed_doc: dict, doc_idx: int):
    conds = parsed_doc["conditions"]
    memo = {}
    for ck, val in conds.items():
        if ck.startswith("c"):
            continue
        op = "OR" if ck.startswith("or") else "AND"
        children = []
        for item in val:
            if item.startswith("c"):
                children.append(("VAR", f"doc{doc_idx}-{item}"))
            else:
                children.append(memo[item])
        memo[ck] = (op, children)
    return memo["all (and)"]


def ast_vars(node) -> set:
    if node[0] == "VAR":
        return {node[1]}
    s = set()
    for ch in node[1]:
        s |= ast_vars(ch)
    return s


def eval_ast(node, assign: Dict[str, Optional[bool]]) -> Optional[bool]:
    """Three-valued Kleene evaluation: True, False, or None (unknown)."""
    op = node[0]
    if op == "VAR":
        return assign.get(node[1], None)
    vals = [eval_ast(ch, assign) for ch in node[1]]
    if op == "AND":
        if any(v is False for v in vals):
            return False
        if all(v is True for v in vals):
            return True
        return None
    if op == "OR":
        if any(v is True for v in vals):
            return True
        if all(v is False for v in vals):
            return False
        return None
    raise ValueError(op)


def filter_rels_for_vars(rels: List[Tuple[str, str, str]], relevant_vars: set) -> List[Tuple[str, str, str]]:
    return [(a, b, r) for (a, b, r) in rels if a in relevant_vars and b in relevant_vars]


def propagate(assign: Dict[str, Optional[bool]], rels: List[Tuple[str, str, str]]) -> Optional[Dict[str, Optional[bool]]]:
    """Fixed-point unit propagation over relation constraints. Returns None on contradiction."""
    cur = dict(assign)
    changed = True
    while changed:
        changed = False
        for a, b, r in rels:
            va = cur.get(a, None)
            vb = cur.get(b, None)
            if r == "conflicting":
                if va is True and vb is True:
                    return None
                if va is True and vb is None:
                    cur[b] = False; changed = True
                elif vb is True and va is None:
                    cur[a] = False; changed = True
            elif r == "equivalent":
                if va is not None and vb is not None and va != vb:
                    return None
                if va is not None and vb is None:
                    cur[b] = va; changed = True
                elif vb is not None and va is None:
                    cur[a] = vb; changed = True
            elif r == "including":
                # b => a (a includes b)
                if vb is True and va is False:
                    return None
                if vb is True and va is None:
                    cur[a] = True; changed = True
                elif va is False and vb is None:
                    cur[b] = False; changed = True
    return cur


def is_satisfiable(ast_list: list, given: Dict[str, bool], rels: List[Tuple[str, str, str]]) -> bool:
    """Exact backtracking SAT check: exists assignment extending `given` satisfying all ASTs & rels."""
    all_vars = set()
    for a in ast_list:
        all_vars |= ast_vars(a)
    # Also include vars linked transitively via rels to given/all_vars?
    # Keep rels restricted to all_vars union given keys (matches MDCR populate_vals!).
    scope = all_vars | set(given.keys())
    active_rels = filter_rels_for_vars(rels, scope)

    # First propagate given facts
    init_assign: Dict[str, Optional[bool]] = {v: None for v in scope}
    for k, v in given.items():
        if k in init_assign:
            init_assign[k] = v
    init_assign = propagate(init_assign, active_rels)
    if init_assign is None:
        return False

    # Branch only on unassigned vars inside ASTs (smart variable ordering: most constrained first)
    deg = Counter()
    for a, b, _ in active_rels:
        deg[a] += 1
        deg[b] += 1
    free_vars = sorted([v for v in all_vars if init_assign.get(v) is None], key=lambda v: -deg[v])

    def bt(idx: int, cur: Dict[str, Optional[bool]]) -> bool:
        # Early check ASTs
        all_true = True
        for node in ast_list:
            ev = eval_ast(node, cur)
            if ev is False:
                return False
            if ev is None:
                all_true = False
        if all_true:
            return True
        # Find next unassigned var (skip ones assigned by propagation)
        while idx < len(free_vars) and cur.get(free_vars[idx]) is not None:
            idx += 1
        if idx >= len(free_vars):
            return False
        v = free_vars[idx]
        for val in (True, False):
            nxt = dict(cur)
            nxt[v] = val
            nxt = propagate(nxt, active_rels)
            if nxt is not None and bt(idx + 1, nxt):
                return True
        return False

    return bt(0, init_assign)


def solve_question(parsed: list, doc_idxs: List[int], given: Dict[str, bool], rels: List[Tuple[str, str, str]]):
    """Return exact (q0_any: bool, q1_all: bool, q2_max: int)."""
    asts = {di: build_doc_ast(parsed[di], di) for di in doc_idxs}
    q0 = any(is_satisfiable([asts[di]], given, rels) for di in doc_idxs)
    q1 = is_satisfiable([asts[di] for di in doc_idxs], given, rels)
    q2 = 0
    if q1:
        q2 = len(doc_idxs)
    else:
        for k in range(len(doc_idxs) - 1, 0, -1):
            found = False
            for grp in combinations(doc_idxs, k):
                if is_satisfiable([asts[di] for di in grp], given, rels):
                    found = True
                    break
            if found:
                q2 = k
                break
    return q0, q1, q2


def main():
    docs, parsed, qs, cond_texts, doc_conds, norm_rels, pair_label = load_mdcr()
    gold_all = []
    norel_all = []
    flip_q0 = flip_q1 = flip_q2 = flip_any = 0
    q0_dist = Counter(); q1_dist = Counter(); q2_dist = Counter()

    for q in qs:
        given = {c: bool(v) for c, v in zip(q["given_conditions"], q["given_values"])}
        g = solve_question(parsed, q["doc_idxs"], given, norm_rels)
        n = solve_question(parsed, q["doc_idxs"], given, [])
        gold_all.append(g)
        norel_all.append(n)
        q0_dist[g[0]] += 1
        q1_dist[g[1]] += 1
        q2_dist[g[2]] += 1
        if g[0] != n[0]: flip_q0 += 1
        if g[1] != n[1]: flip_q1 += 1
        if g[2] != n[2]: flip_q2 += 1
        if g != n: flip_any += 1

    print(f"Total scenarios: {len(qs)} (x3 = {len(qs)*3} questions)")
    print(f"Gold q0 (any): {dict(q0_dist)}")
    print(f"Gold q1 (all): {dict(q1_dist)}")
    print(f"Gold q2 (max): {dict(sorted(q2_dist.items()))}")
    print(f"No-rels accuracy vs Gold:")
    print(f"  q0 (any): {len(qs)-flip_q0}/{len(qs)} ({100*(1-flip_q0/len(qs)):.1f}%) | flipped={flip_q0}")
    print(f"  q1 (all): {len(qs)-flip_q1}/{len(qs)} ({100*(1-flip_q1/len(qs)):.1f}%) | flipped={flip_q1}")
    print(f"  q2 (max): {len(qs)-flip_q2}/{len(qs)} ({100*(1-flip_q2/len(qs)):.1f}%) | flipped={flip_q2}")
    print(f"  Scenarios where >=1 Q flips without rels: {flip_any}/{len(qs)} ({100*flip_any/len(qs):.1f}%)")

    # Save computed gold cache
    out_path = Path("/Volumes/1Tb/projects/durit-cartridge-verifier/data/mdcr_gold.json")
    json.dump([{"idx": i, "doc_idxs": q["doc_idxs"], "q0": g[0], "q1": g[1], "q2": g[2],
                "norel_q0": n[0], "norel_q1": n[1], "norel_q2": n[2]}
               for i, (q, g, n) in enumerate(zip(qs, gold_all, norel_all))],
              open(out_path, "w"), indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
