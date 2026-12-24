"""Standalone exact branch-and-bound Soft-Energy solver (zero local paths)."""

from __future__ import annotations

from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def eval_ast(node, assignment: Dict[str, Optional[bool]]) -> Optional[bool]:
    """Three-valued (Kleene) evaluation of a boolean AST node."""
    op = node[0]
    if op == "VAR":
        return assignment.get(node[1], None)
    if op == "NOT":
        v = eval_ast(node[1], assignment)
        return None if v is None else (not v)
    if op == "AND":
        has_none = False
        for ch in node[1]:
            v = eval_ast(ch, assignment)
            if v is False:
                return False
            if v is None:
                has_none = True
        return None if has_none else True
    if op == "OR":
        has_none = False
        for ch in node[1]:
            v = eval_ast(ch, assignment)
            if v is True:
                return True
            if v is None:
                has_none = True
        return None if has_none else False
    raise ValueError(f"Unknown AST op: {op}")


def ast_vars(node) -> set:
    op = node[0]
    if op == "VAR":
        return {node[1]}
    if op == "NOT":
        return ast_vars(node[1])
    out = set()
    for ch in node[1]:
        out |= ast_vars(ch)
    return out


def rel_violation_energy(va: bool, vb: bool, rel: str, w: float) -> float:
    if rel == "conflicting":
        return w if (va and vb) else 0.0
    if rel == "equivalent":
        return w if (va != vb) else 0.0
    if rel == "including":
        # b => a violated iff b=True and a=False
        return w if (vb and not va) else 0.0
    return 0.0


def soft_min_energy_for_doc_subset(
    ast_list: Sequence,
    all_vars: Iterable[str],
    unary_cost: Dict[str, Tuple[float, float]],
    active_rels: Sequence[Tuple[str, str, str, float]],
    lam_rel: float = 1.0,
) -> float:
    """Exact global minimum energy E*(S) over z in {0, 1}^V satisfying all ASTs.

    unary_cost[v] = (cost_if_False, cost_if_True) >= 0.
    active_rels contains (a, b, rel_type, weight) where rel_type in
    {"conflicting", "equivalent", "including"}.
    """
    vars_list = sorted(all_vars)
    vars_list.sort(key=lambda v: -abs(unary_cost[v][1] - unary_cost[v][0]))
    v_idx = {v: i for i, v in enumerate(vars_list)}

    rels_by_max: List[List[Tuple[str, str, str, float]]] = [[] for _ in range(len(vars_list))]
    for a, b, r, w in active_rels:
        if a in v_idx and b in v_idx:
            ia, ib = v_idx[a], v_idx[b]
            rels_by_max[max(ia, ib)].append((a, b, r, lam_rel * w))

    rem_min = [0.0] * (len(vars_list) + 1)
    for i in range(len(vars_list) - 1, -1, -1):
        c0, c1 = unary_cost[vars_list[i]]
        rem_min[i] = rem_min[i + 1] + min(c0, c1)

    best = [1e18]
    cur: Dict[str, Optional[bool]] = {v: None for v in vars_list}

    def dfs(i: int, e: float) -> None:
        if e + rem_min[i] >= best[0] - 1e-9:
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
        # Explore cheaper unary branch first for tighter pruning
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
    return float(best[0])


def soft_solve_question(
    doc_idxs: Sequence[int],
    doc_asts: Dict[int, object],
    doc_conds: Dict[int, Sequence[str]],
    soft_ir_probs: Dict[str, Tuple[float, float, float]],
    weighted_rels: Sequence[Tuple[str, str, str, float]],
    lam_rel: float = 1.0,
    tau_single: float = 0.45,
    tau_multi: Optional[float] = None,
    eps: float = 1e-4,
) -> Tuple[bool, bool, int, Dict[Tuple[int, ...], float]]:
    """Solve MDCR (q0_any, q1_all, q2_max) via Soft-Energy minimization.

    soft_ir_probs[c] = (p_F, p_T, p_U).
    """
    tau_m = tau_single if tau_multi is None else tau_multi
    unary: Dict[str, Tuple[float, float]] = {}
    for di in doc_idxs:
        for c in doc_conds[di]:
            pF, pT, pU = soft_ir_probs[c]
            s = max(pF + pT + pU, 1e-9)
            pF, pT, pU = pF / s, pT / s, pU / s
            # Equal-baseline negative log-odds shifted so min(c0, c1) == 0
            c0 = float(-np.log(max(pF + 0.5 * pU, eps)))
            c1 = float(-np.log(max(pT + 0.5 * pU, eps)))
            m = min(c0, c1)
            unary[c] = (c0 - m, c1 - m)

    energies: Dict[Tuple[int, ...], float] = {}
    q0 = False
    q1 = False
    q2 = 0
    for r in range(1, len(doc_idxs) + 1):
        tau = tau_single if r == 1 else tau_m
        for sub in combinations(doc_idxs, r):
            vset = set()
            asts = []
            for di in sub:
                vset |= set(doc_conds[di])
                asts.append(doc_asts[di])
            act = [(a, b, rel, w) for a, b, rel, w in weighted_rels if a in vset and b in vset]
            e_star = soft_min_energy_for_doc_subset(asts, vset, unary, act, lam_rel=lam_rel)
            energies[sub] = e_star
            if e_star <= tau:
                q0 = True
                if r > q2:
                    q2 = r
                if r == len(doc_idxs):
                    q1 = True
    return q0, q1, q2, energies


def hard_sat_solve_question(
    doc_idxs: Sequence[int],
    doc_asts: Dict[int, object],
    doc_conds: Dict[int, Sequence[str]],
    soft_ir_probs: Dict[str, Tuple[float, float, float]],
    weighted_rels: Sequence[Tuple[str, str, str, float]],
) -> Tuple[bool, bool, int]:
    """Hard SAT ablation baseline (argmax T/F/U + zero-tolerance relation enforcement)."""
    unary: Dict[str, Tuple[float, float]] = {}
    for di in doc_idxs:
        for c in doc_conds[di]:
            pF, pT, pU = soft_ir_probs[c]
            if pF >= pT and pF >= pU:
                unary[c] = (0.0, 1e6)
            elif pT >= pF and pT >= pU:
                unary[c] = (1e6, 0.0)
            else:
                unary[c] = (0.0, 0.0)
    q0, q1, q2, _ = soft_solve_question(
        doc_idxs, doc_asts, doc_conds, soft_ir_probs, weighted_rels, lam_rel=1e6, tau_single=0.5, tau_multi=0.5
    )
    return q0, q1, q2
