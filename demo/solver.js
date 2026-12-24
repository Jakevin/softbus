(function (global) {
  "use strict";

  function astVars(node, out) {
    const vars = out || new Set();
    if (node[0] === "VAR") {
      vars.add(node[1]);
      return vars;
    }
    const children = node[1];
    for (let i = 0; i < children.length; i++) {
      astVars(children[i], vars);
    }
    return vars;
  }

  function evalAst(node, assign) {
    const op = node[0];
    if (op === "VAR") {
      const val = assign[node[1]];
      return val === undefined ? null : val;
    }
    const children = node[1];
    if (op === "AND") {
      let hasNull = false;
      for (let i = 0; i < children.length; i++) {
        const v = evalAst(children[i], assign);
        if (v === false) return false;
        if (v === null) hasNull = true;
      }
      return hasNull ? null : true;
    }
    if (op === "OR") {
      let hasNull = false;
      for (let i = 0; i < children.length; i++) {
        const v = evalAst(children[i], assign);
        if (v === true) return true;
        if (v === null) hasNull = true;
      }
      return hasNull ? null : false;
    }
    throw new Error("Unknown AST op: " + op);
  }

  function relViolationEnergy(va, vb, r, w) {
    if (r === "conflicting") return va && vb ? w : 0.0;
    if (r === "equivalent") return va !== vb ? w : 0.0;
    if (r === "including") return vb && !va ? w : 0.0; // b => a
    return 0.0;
  }

  function combinations(arr, k) {
    const out = [];
    const cur = [];
    function rec(start) {
      if (cur.length === k) {
        out.push(cur.slice());
        return;
      }
      for (let i = start; i <= arr.length - (k - cur.length); i++) {
        cur.push(arr[i]);
        rec(i + 1);
        cur.pop();
      }
    }
    rec(0);
    return out;
  }

  function extractGpaThreshold(text) {
    const low = String(text || "").toLowerCase();
    if (!low.includes("gpa") && !low.includes("grade point average")) return null;
    let m = low.match(/(\d\.\d{1,2})\s*(?:out of|on a|\/|\s*gpa|\s*or|\s*minimum|\s*average|\s*\.|,|$)/);
    if (!m) {
      m = low.match(/(?:gpa|average|minimum|least)\D{0,18}(\d\.\d{1,2})/);
    }
    if (m) {
      const val = parseFloat(m[1]);
      if (val >= 1.0 && val <= 4.0) return val;
    }
    return null;
  }

  function numericOverrideLabel(textA, textB) {
    const ga = extractGpaThreshold(textA);
    const gb = extractGpaThreshold(textB);
    if (ga === null || gb === null) return null;
    const kw = ["not less than", "at least", "minimum", "or higher", "or above", "maintain"];
    const la = String(textA || "").toLowerCase();
    const lb = String(textB || "").toLowerCase();
    if (!kw.some((w) => la.includes(w)) || !kw.some((w) => lb.includes(w))) return null;
    if (Math.abs(ga - gb) < 1e-6) return { rel: "equivalent", dir: [0, 1], ga, gb };
    if (ga > gb) return { rel: "included", dir: [1, 0], ga, gb }; // A => B
    return { rel: "including", dir: [0, 1], ga, gb }; // B => A
  }

  function softMinEnergyForDocSubset(astList, allVars, unaryCost, activeRels, lamRel) {
    const varsList = Array.from(allVars).sort();
    varsList.sort((a, b) => {
      const ga = Math.abs(unaryCost[a][1] - unaryCost[a][0]);
      const gb = Math.abs(unaryCost[b][1] - unaryCost[b][0]);
      if (gb !== ga) return gb - ga;
      return a < b ? -1 : a > b ? 1 : 0;
    });
    const n = varsList.length;
    const vIdx = {};
    for (let i = 0; i < n; i++) vIdx[varsList[i]] = i;

    const relsByMax = Array.from({ length: n }, () => []);
    for (let i = 0; i < activeRels.length; i++) {
      const rel = activeRels[i];
      if (rel.a in vIdx && rel.b in vIdx) {
        const mx = Math.max(vIdx[rel.a], vIdx[rel.b]);
        relsByMax[mx].push({ a: rel.a, b: rel.b, r: rel.r, w: lamRel * rel.w, rawW: rel.w, num_tool: !!rel.num_tool });
      }
    }

    const remMin = new Array(n + 1).fill(0.0);
    for (let i = n - 1; i >= 0; i--) {
      const [c0, c1] = unaryCost[varsList[i]];
      remMin[i] = remMin[i + 1] + Math.min(c0, c1);
    }

    let bestE = 1e18;
    let bestAssign = null;
    const cur = {};
    for (let i = 0; i < n; i++) cur[varsList[i]] = null;

    function dfs(i, e) {
      if (e + remMin[i] >= bestE - 1e-9) return;
      let allTrue = true;
      for (let k = 0; k < astList.length; k++) {
        const ev = evalAst(astList[k], cur);
        if (ev === false) return;
        if (ev === null) allTrue = false;
      }
      if (i === n) {
        if (allTrue && e < bestE) {
          bestE = e;
          bestAssign = Object.assign({}, cur);
        }
        return;
      }
      const v = varsList[i];
      const [c0, c1] = unaryCost[v];
      const order = c1 <= c0 ? [true, false] : [false, true];
      const rlist = relsByMax[i];
      for (let oi = 0; oi < 2; oi++) {
        const val = order[oi];
        cur[v] = val;
        let de = val ? c1 : c0;
        for (let ri = 0; ri < rlist.length; ri++) {
          const rr = rlist[ri];
          de += relViolationEnergy(cur[rr.a], cur[rr.b], rr.r, rr.w);
        }
        dfs(i + 1, e + de);
      }
      cur[v] = null;
    }

    dfs(0, 0.0);
    if (bestE > 1e17 || bestAssign === null) {
      return { energy: null, unaryEnergy: null, relEnergy: null, assign: null, violatedRels: [], flippedVars: [] };
    }

    let unaryE = 0.0;
    const flippedVars = [];
    for (let i = 0; i < n; i++) {
      const v = varsList[i];
      const [c0, c1] = unaryCost[v];
      const val = bestAssign[v];
      const cost = val ? c1 : c0;
      unaryE += cost;
      if (cost > 1e-6) flippedVars.push({ cid: v, assigned: val, cost });
    }
    let relE = 0.0;
    const violatedRels = [];
    for (let i = 0; i < activeRels.length; i++) {
      const rel = activeRels[i];
      if (rel.a in bestAssign && rel.b in bestAssign) {
        const ve = relViolationEnergy(bestAssign[rel.a], bestAssign[rel.b], rel.r, lamRel * rel.w);
        if (ve > 1e-6) {
          relE += ve;
          violatedRels.push({ a: rel.a, b: rel.b, r: rel.r, w: rel.w, cost: ve });
        }
      }
    }
    return {
      energy: bestE,
      unaryEnergy: unaryE,
      relEnergy: relE,
      assign: bestAssign,
      violatedRels,
      flippedVars,
    };
  }

  function buildUnaryCosts(scope, softGiven) {
    const uc = {};
    scope.forEach((v) => {
      if (v in softGiven) {
        const [pf, pt] = softGiven[v];
        uc[v] = [Math.max(0.0, pt - pf), Math.max(0.0, pf - pt)];
      } else {
        uc[v] = [0.0, 0.0];
      }
    });
    return uc;
  }

  function softSolveQuestion(docsById, docIdxs, softGiven, wRels, lamRel, energyThresh) {
    const asts = {};
    for (let i = 0; i < docIdxs.length; i++) {
      const di = docIdxs[i];
      asts[di] = docsById[di].ast;
    }

    function solveSubset(grp) {
      const subAsts = grp.map((di) => asts[di]);
      const scope = new Set();
      subAsts.forEach((a) => astVars(a, scope));
      const uc = buildUnaryCosts(scope, softGiven);
      const active = wRels.filter((rel) => scope.has(rel.a) && scope.has(rel.b));
      const res = softMinEnergyForDocSubset(subAsts, scope, uc, active, lamRel);
      const feasible = res.energy !== null && res.energy <= energyThresh + 1e-12;
      return {
        docs: grp.slice(),
        feasible,
        energy: res.energy,
        unaryEnergy: res.unaryEnergy,
        relEnergy: res.relEnergy,
        assign: res.assign,
        violatedRels: res.violatedRels,
        flippedVars: res.flippedVars,
        activeRelCount: active.length,
      };
    }

    const subsetDetails = [];
    for (let k = 1; k <= docIdxs.length; k++) {
      const grps = combinations(docIdxs, k);
      for (let i = 0; i < grps.length; i++) {
        subsetDetails.push(solveSubset(grps[i]));
      }
    }

    const singles = subsetDetails.filter((d) => d.docs.length === 1);
    const full = subsetDetails.find((d) => d.docs.length === docIdxs.length) || { feasible: false };
    const q0 = singles.some((d) => d.feasible);
    const q1 = docIdxs.length > 0 ? full.feasible : false;
    let q2 = 0;
    for (let i = 0; i < subsetDetails.length; i++) {
      if (subsetDetails[i].feasible && subsetDetails[i].docs.length > q2) {
        q2 = subsetDetails[i].docs.length;
      }
    }
    return { q0, q1, q2, subsetDetails };
  }

  function propagate(assign, rels) {
    const cur = Object.assign({}, assign);
    let changed = true;
    while (changed) {
      changed = false;
      for (let i = 0; i < rels.length; i++) {
        const rel = rels[i];
        const va = cur[rel.a] === undefined ? null : cur[rel.a];
        const vb = cur[rel.b] === undefined ? null : cur[rel.b];
        if (rel.r === "conflicting") {
          if (va === true && vb === true) return null;
          if (va === true && vb === null) { cur[rel.b] = false; changed = true; }
          else if (vb === true && va === null) { cur[rel.a] = false; changed = true; }
        } else if (rel.r === "equivalent") {
          if (va !== null && vb !== null && va !== vb) return null;
          if (va !== null && vb === null) { cur[rel.b] = va; changed = true; }
          else if (vb !== null && va === null) { cur[rel.a] = vb; changed = true; }
        } else if (rel.r === "including") {
          if (vb === true && va === false) return null;
          if (vb === true && va === null) { cur[rel.a] = true; changed = true; }
          else if (va === false && vb === null) { cur[rel.b] = false; changed = true; }
        }
      }
    }
    return cur;
  }

  function isSatisfiable(astList, given, rels) {
    const allVars = new Set();
    astList.forEach((a) => astVars(a, allVars));
    const scope = new Set(allVars);
    Object.keys(given).forEach((k) => scope.add(k));
    const active = rels.filter((rel) => scope.has(rel.a) && scope.has(rel.b));

    let init = {};
    scope.forEach((v) => { init[v] = null; });
    Object.keys(given).forEach((k) => { if (k in init) init[k] = given[k]; });
    init = propagate(init, active);
    if (init === null) return false;

    const deg = {};
    active.forEach((rel) => {
      deg[rel.a] = (deg[rel.a] || 0) + 1;
      deg[rel.b] = (deg[rel.b] || 0) + 1;
    });
    const freeVars = Array.from(allVars)
      .filter((v) => init[v] === null)
      .sort((a, b) => (deg[b] || 0) - (deg[a] || 0) || (a < b ? -1 : a > b ? 1 : 0));

    function bt(idx, cur) {
      let allTrue = true;
      for (let i = 0; i < astList.length; i++) {
        const ev = evalAst(astList[i], cur);
        if (ev === false) return false;
        if (ev === null) allTrue = false;
      }
      if (allTrue) return true;
      while (idx < freeVars.length && cur[freeVars[idx]] !== null) idx++;
      if (idx >= freeVars.length) return false;
      const v = freeVars[idx];
      for (let valIdx = 0; valIdx < 2; valIdx++) {
        const val = valIdx === 0;
        let nxt = Object.assign({}, cur);
        nxt[v] = val;
        nxt = propagate(nxt, active);
        if (nxt !== null && bt(idx + 1, nxt)) return true;
      }
      return false;
    }

    return bt(0, init);
  }

  function softToHardGiven(softGiven) {
    const hard = {};
    Object.keys(softGiven).forEach((cid) => {
      const [pf, pt, pu] = softGiven[cid];
      // Argmax over (F, T, U): commit binary if T or F wins
      if (pt >= pf && pt >= pu) hard[cid] = true;
      else if (pf > pt && pf >= pu) hard[cid] = false;
    });
    return hard;
  }

  function hardSatSolveQuestion(docsById, docIdxs, hardGiven, rels) {
    const asts = {};
    docIdxs.forEach((di) => { asts[di] = docsById[di].ast; });
    const q0 = docIdxs.some((di) => isSatisfiable([asts[di]], hardGiven, rels));
    const q1 = docIdxs.length > 0 && isSatisfiable(docIdxs.map((di) => asts[di]), hardGiven, rels);
    let q2 = 0;
    if (q1) {
      q2 = docIdxs.length;
    } else {
      for (let k = docIdxs.length - 1; k >= 1; k--) {
        const grps = combinations(docIdxs, k);
        if (grps.some((g) => isSatisfiable(g.map((di) => asts[di]), hardGiven, rels))) {
          q2 = k;
          break;
        }
      }
    }
    return { q0, q1, q2 };
  }

  const api = {
    astVars,
    evalAst,
    relViolationEnergy,
    combinations,
    extractGpaThreshold,
    numericOverrideLabel,
    softMinEnergyForDocSubset,
    softSolveQuestion,
    softToHardGiven,
    hardSatSolveQuestion,
    isSatisfiable,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    global.SoftBusSolver = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
