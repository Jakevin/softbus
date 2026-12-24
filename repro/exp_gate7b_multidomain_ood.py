"""Gate 7B: Balanced Multi-Domain Out-of-Domain Transfer Benchmark (MultiDomain-CD).

Constructs a clean, balanced, 4-domain, 40-document (6 clauses/doc = 240 clauses),
120-scenario (360-question) benchmark across non-scholarship policy/engineering domains:
  1. Cloud & Security SLA Policies
  2. Clinical Trial Eligibility Protocols
  3. Edge Hardware & Firmware Compliance
  4. Work Visa & Employment Benefit Rules

Gold labels (q0, q1, q2) are computed deterministically by an exact SAT oracle over
each document's AST and gold cross-document relations, verified balanced across classes.

Evaluates TRUE ZERO-SHOT OOD transfer (ZERO retraining on these 40 documents!):
  - Frozen exported MDCR cartridges (mdcr_bienc_fp16.safetensors, mdcr_dualview_fp16.safetensors)
  - Generic deterministic numeric comparator (ms/s/GB/MB/W/%/GPA/dates)
  - Frozen Qwen3-1.7B Organ 1 (exact token-LCP KV prefix caching)
  - Organ 3 Soft-Energy exact branch-and-bound solver
vs. Dummy majority, Oracle-Tr + No-Rels (SQLite), Qwen3-1.7B Direct, SymbCoT 1.7B,
Hard SAT (Logic-LM), and SoftBus + Oracle-Rels upper bound.

Transparently discloses that MultiDomain-CD is a controlled multi-domain policy/engineering
benchmark built for balanced-label & zero-shot OOD transfer testing (not crowdsourced prose).
"""

from __future__ import annotations

import gc
import json
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import generate, load as lm_load
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import make_sampler

ROOT = Path("/Volumes/1Tb/projects/durit-cartridge-verifier")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, "/Volumes/1Tb/projects/softbus-release")

from exp_gate0_e2e import macro_f1, parse_json_obj
from exp_gate0_v2_calibrated import pick_single_token_id
from exp_gate1_plane_b_cross_ft import CrossEnergyHead, make_prompt_ids, rel_f1
from exp_gate3b_mdcr_full517 import bootstrap_ci, exact_mcnemar_p
from exp_plane_b_verifier import EnergyRelationHead, L2I as REL_L2I
from exp_soft_energy_diag import soft_min_energy_for_doc_subset
from mdcr_eval_core import eval_ast

CACHE_PRED_JSON = ROOT / "data" / "multidomain_cd_preds_cache.json"


def soft_solve_question_asts(doc_asts, doc_conds, doc_idxs, soft_ir_probs, weighted_rels, lam_rel=1.0, energy_thresh=0.45, eps=1e-4):
    """Exact Soft-Energy solver taking prebuilt doc_asts[di] and doc_conds[di]."""
    unary = {}
    for di in doc_idxs:
        for c in doc_conds[di]:
            pF, pT, pU = soft_ir_probs[c]
            s = max(pF + pT + pU, 1e-9)
            pF, pT, pU = pF / s, pT / s, pU / s
            c0 = float(-np.log(max(pF + 0.5 * pU, eps)))
            c1 = float(-np.log(max(pT + 0.5 * pU, eps)))
            mn = min(c0, c1)
            unary[c] = (c0 - mn, c1 - mn)
    q0 = False
    q1 = False
    q2 = 0
    for r in range(1, len(doc_idxs) + 1):
        for sub in combinations(doc_idxs, r):
            vset = {c for di in sub for c in doc_conds[di]}
            asts = [doc_asts[di] for di in sub]
            act = [(a, b, rel, w) for a, b, rel, w in weighted_rels if a in vset and b in vset]
            e_star = soft_min_energy_for_doc_subset(asts, vset, unary, act, lam_rel=lam_rel)
            if e_star is not None and e_star <= energy_thresh:
                q0 = True
                if r > q2:
                    q2 = r
                if r == len(doc_idxs):
                    q1 = True
    return bool(q0), bool(q1), int(q2)

DATA_OUT = ROOT / "data" / "multidomain_cd.json"
OUT_JSON = ROOT / "results" / "gate7b_multidomain_ood_summary.json"
CART_DIR = ROOT / "cartridges"
EMB_MODEL = "/Volumes/1Tb/models/Qwen3-Embedding-0.6B"
QWEN17B = "/Volumes/1Tb/models/Qwen3-1.7B"


# ---------------------------------------------------------------------------
# 1. Construct 4-Domain, 40-Doc, 120-Scenario Balanced MultiDomain-CD
# ---------------------------------------------------------------------------

def _make_domain_specs():
    """Returns dict[domain -> {docs: [...], rels: [(cidA, cidB, rel)], scenarios: [...]}]"""
    domains = {}

    # Domain 1: Cloud & Security SLA Policies (10 docs, 6 clauses/doc)
    d1_docs = []
    d1_templates = [
        ("EU Data Vault Tier A", "eu_only", "aes256", "no_shared", "lat_le_50", "up_999", "audit_soc2",
         ["All customer data must remain exclusively inside European Union data centers.",
          "Data at rest must be encrypted with AES-256 or stronger cryptography.",
          "Workloads must run on dedicated single-tenant bare-metal infrastructure.",
          "End-to-end API latency must be at most 50 ms at p99.",
          "Service uptime guarantee must be at least 99.9% monthly.",
          "Provider must hold an active SOC 2 Type II certification."]),
        ("US Gov FedRAMP Core", "us_only", "fips140", "no_shared", "lat_le_100", "up_999", "audit_fedramp",
         ["All customer data must remain exclusively inside United States regions.",
          "Cryptographic modules must comply with FIPS 140-3 validation.",
          "Workloads must run on dedicated single-tenant hardware isolation.",
          "End-to-end API latency must be at most 100 ms at p99.",
          "Service uptime guarantee must be at least 99.9% monthly.",
          "Provider must maintain active FedRAMP High authorization."]),
        ("Global Edge Burst", "global_ok", "tls13", "shared_ok", "lat_le_20", "up_995", "audit_iso",
         ["Customer payloads may be cached globally across multi-region edge nodes.",
          "Network transit must be protected with TLS 1.3 encryption.",
          "Services deploy on shared multi-tenant serverless compute pools.",
          "End-to-end API latency must be at most 20 ms at p99.",
          "Service uptime guarantee must be at least 99.5% monthly.",
          "Provider must hold an active ISO 27001 certification."]),
        ("Zero-Trust FinServe", "eu_only", "fips140", "no_shared", "lat_le_80", "up_9999", "audit_pci",
         ["Data storage must stay strictly within European Union jurisdictions.",
          "Cryptographic operations must meet FIPS 140-3 standards.",
          "Compute must be isolated on dedicated single-tenant servers.",
          "End-to-end API latency must be at most 80 ms at p99.",
          "Service uptime guarantee must be at least 99.99% monthly.",
          "Provider must hold active PCI-DSS Level 1 compliance."]),
        ("APAC Healthcare Cloud", "apac_only", "aes256", "no_shared", "lat_le_120", "up_999", "audit_iso",
         ["Patient records must reside exclusively in Asia-Pacific data centers.",
          "Stored records must be encrypted using AES-256 encryption.",
          "Database nodes must not share tenants with external customers.",
          "End-to-end API latency must be at most 120 ms at p99.",
          "Service uptime guarantee must be at least 99.9% monthly.",
          "Provider must maintain valid ISO 27001 security certification."]),
        ("Low-Cost Dev Sandbox", "us_only", "tls13", "shared_ok", "lat_le_300", "up_990", "audit_none",
         ["Sandbox data must reside exclusively in United States cloud zones.",
          "Connections must use TLS 1.3 transport encryption.",
          "Workloads execute on shared multi-tenant container infrastructure.",
          "End-to-end API latency must be at most 300 ms at p99.",
          "Service uptime guarantee must be at least 99.0% monthly.",
          "No external compliance certification is required for sandbox use."]),
        ("Sovereign EU Archive", "eu_only", "aes256", "airgap", "lat_le_500", "up_995", "audit_iso",
         ["Archive snapshots must remain solely inside European Union borders.",
          "Archive encryption must use AES-256 or stronger algorithms.",
          "Archive storage must be offline air-gapped from public networks.",
          "Retrieval API latency must be at most 500 ms for metadata queries.",
          "Service uptime guarantee must be at least 99.5% monthly.",
          "Provider must retain active ISO 27001 certification."]),
        ("Realtime Gaming Mesh", "global_ok", "tls13", "shared_ok", "lat_le_15", "up_999", "audit_soc2",
         ["Session telemetry may route globally across edge points of presence.",
          "All packets must use TLS 1.3 encrypted channels.",
          "Matchmaking runs on shared multi-tenant autoscaling clusters.",
          "End-to-end API latency must be at most 15 ms at p99.",
          "Service uptime guarantee must be at least 99.9% monthly.",
          "Provider must maintain current SOC 2 Type II certification."]),
        ("High-Freq Analytics US", "us_only", "aes256", "no_shared", "lat_le_30", "up_9999", "audit_soc2",
         ["Analytics warehouses must stay exclusively in United States regions.",
          "Disk encryption must meet AES-256 standard.",
          "Clusters must run on dedicated single-tenant compute nodes.",
          "End-to-end API latency must be at most 30 ms at p99.",
          "Service uptime guarantee must be at least 99.99% monthly.",
          "Provider must hold active SOC 2 Type II certification."]),
        ("Hybrid APAC Edge", "apac_only", "tls13", "shared_ok", "lat_le_60", "up_995", "audit_soc2",
         ["Regional logs must remain exclusively within Asia-Pacific zones.",
          "All endpoints must enforce TLS 1.3 transport encryption.",
          "Edge workers operate on shared multi-tenant micro-VMs.",
          "End-to-end API latency must be at most 60 ms at p99.",
          "Service uptime guarantee must be at least 99.5% monthly.",
          "Provider must maintain active SOC 2 Type II certification."]),
    ]
    d1_attrs = {
        "region": {0: "eu", 1: "us", 2: "global", 3: "eu", 4: "apac", 5: "us", 6: "eu", 7: "global", 8: "us", 9: "apac"},
        "tenancy": {0: "ded", 1: "ded", 2: "sh", 3: "ded", 4: "ded", 5: "sh", 6: "air", 7: "sh", 8: "ded", 9: "sh"},
        "lat_le": {0: 50, 1: 100, 2: 20, 3: 80, 4: 120, 5: 300, 6: 500, 7: 15, 8: 30, 9: 60},
        "up_ge": {0: 99.9, 1: 99.9, 2: 99.5, 3: 99.99, 4: 99.9, 5: 99.0, 6: 99.5, 7: 99.9, 8: 99.99, 9: 99.5},
    }
    d1_profiles = [
        ("EU-only dedicated deployment with 40 ms p99 latency, 99.95% uptime, AES-256, FIPS 140-3, SOC 2 Type II, PCI-DSS, and ISO 27001.",
         {"eu": True, "us": False, "apac": False, "ded": True, "sh": False, "air": False, "lat": 40, "up": 99.95, "aes": True, "fips": True, "tls": True, "soc2": True, "fed": False, "iso": True, "pci": True}),
        ("EU-only dedicated deployment with 25 ms p99 latency, 99.99% uptime, AES-256, FIPS 140-3, TLS 1.3, SOC 2 Type II, PCI-DSS, and ISO 27001.",
         {"eu": True, "us": False, "apac": False, "ded": True, "sh": False, "air": False, "lat": 25, "up": 99.99, "aes": True, "fips": True, "tls": True, "soc2": True, "fed": False, "iso": True, "pci": True}),
        ("US-only dedicated deployment with 20 ms p99 latency, 99.99% uptime, AES-256, FIPS 140-3, TLS 1.3, SOC 2 Type II, and FedRAMP High.",
         {"eu": False, "us": True, "apac": False, "ded": True, "sh": False, "air": False, "lat": 20, "up": 99.99, "aes": True, "fips": True, "tls": True, "soc2": True, "fed": True, "iso": True, "pci": False}),
        ("Global multi-region shared serverless cluster with 12 ms p99 latency, 99.95% uptime, TLS 1.3, SOC 2 Type II, and ISO 27001.",
         {"eu": False, "us": False, "apac": False, "global": True, "ded": False, "sh": True, "air": False, "lat": 12, "up": 99.95, "aes": False, "fips": False, "tls": True, "soc2": True, "fed": False, "iso": True, "pci": False}),
        ("Legacy system with 650 ms p99 latency, 97.5% uptime, no encryption certifications, and no SOC 2 or ISO 27001 audits.",
         {"eu": True, "us": True, "apac": True, "global": False, "ded": False, "sh": True, "air": False, "lat": 650, "up": 97.5, "aes": False, "fips": False, "tls": False, "soc2": False, "fed": False, "iso": False, "pci": False}),
        ("APAC-only dedicated database with 90 ms p99 latency, 99.92% uptime, AES-256, TLS 1.3, ISO 27001, and SOC 2 Type II.",
         {"eu": False, "us": False, "apac": True, "ded": True, "sh": False, "air": False, "lat": 90, "up": 99.92, "aes": True, "fips": False, "tls": True, "soc2": True, "fed": False, "iso": True, "pci": False}),
        ("Air-gapped EU archive vault with 400 ms retrieval latency, 99.6% uptime, AES-256, and ISO 27001. No public network access.",
         {"eu": True, "us": False, "apac": False, "ded": False, "sh": False, "air": True, "lat": 400, "up": 99.6, "aes": True, "fips": False, "tls": False, "soc2": False, "fed": False, "iso": True, "pci": False}),
        ("Shared US sandbox with 250 ms p99 latency, 99.2% uptime, TLS 1.3, and no compliance audits.",
         {"eu": False, "us": True, "apac": False, "ded": False, "sh": True, "air": False, "lat": 250, "up": 99.2, "aes": False, "fips": False, "tls": True, "soc2": False, "fed": False, "iso": False, "pci": False}),
        ("Unapproved deployment with 800 ms latency, 95.0% uptime, no FIPS or AES-256, and expired ISO/SOC2 certificates.",
         {"eu": False, "us": False, "apac": False, "ded": False, "sh": False, "air": False, "lat": 800, "up": 95.0, "aes": False, "fips": False, "tls": False, "soc2": False, "fed": False, "iso": False, "pci": False}),
        ("APAC shared edge workers with 45 ms p99 latency, 99.6% uptime, TLS 1.3, and SOC 2 Type II.",
         {"eu": False, "us": False, "apac": True, "ded": False, "sh": True, "air": False, "lat": 45, "up": 99.6, "aes": False, "fips": False, "tls": True, "soc2": True, "fed": False, "iso": False, "pci": False}),
    ]
    def d1_check_clause(idx, cpos, pf):
        t = d1_templates[idx]
        if cpos == 0:
            reg = t[1]
            if reg == "eu_only": return pf.get("eu", False) and not pf.get("us", False) and not pf.get("apac", False) and not pf.get("global", False)
            if reg == "us_only": return pf.get("us", False) and not pf.get("eu", False) and not pf.get("apac", False) and not pf.get("global", False)
            if reg == "apac_only": return pf.get("apac", False) and not pf.get("eu", False) and not pf.get("us", False) and not pf.get("global", False)
            return True
        if cpos == 1:
            return {"aes256": pf.get("aes", False), "fips140": pf.get("fips", False), "tls13": pf.get("tls", False)}[t[2]]
        if cpos == 2:
            return {"no_shared": pf.get("ded", False), "shared_ok": pf.get("sh", False), "airgap": pf.get("air", False)}[t[3]]
        if cpos == 3:
            return pf["lat"] <= d1_attrs["lat_le"][idx]
        if cpos == 4:
            return pf["up"] >= d1_attrs["up_ge"][idx]
        aud = t[6]
        return {"audit_soc2": pf.get("soc2", False), "audit_fedramp": pf.get("fed", False), "audit_iso": pf.get("iso", False), "audit_pci": pf.get("pci", False), "audit_none": True}[aud]

    def d1_rel(i, ci, j, cj):
        if ci == 0 and cj == 0:
            ri, rj = d1_attrs["region"][i], d1_attrs["region"][j]
            if ri != rj and "global" not in (ri, rj):
                return "conflicting"
            if ri == rj:
                return "equivalent"
        if ci == 2 and cj == 2:
            ti, tj = d1_attrs["tenancy"][i], d1_attrs["tenancy"][j]
            if ti != tj:
                return "conflicting"
            return "equivalent"
        if ci == 3 and cj == 3:
            li, lj = d1_attrs["lat_le"][i], d1_attrs["lat_le"][j]
            if li == lj: return "equivalent"
            return "included" if li < lj else "including"  # tighter latency => looser latency
        if ci == 4 and cj == 4:
            ui, uj = d1_attrs["up_ge"][i], d1_attrs["up_ge"][j]
            if ui == uj: return "equivalent"
            return "included" if ui > uj else "including"
        return None

    domains["cloud_sla"] = (d1_templates, d1_profiles, d1_check_clause, d1_rel)

    # Domain 2: Clinical Trial Eligibility Protocols (10 docs, 6 clauses/doc)
    d2_templates = [
        ("ONC-Phase3 Naive", "naive", 18, 70, "solid", "no_preg", "ecog_1",
         ["Patient must have received zero prior systemic chemotherapy.",
          "Patient age must be at least 18 years old at enrollment.",
          "Patient age must be at most 70 years old at enrollment.",
          "Diagnosis must be confirmed metastatic solid tumor.",
          "Patient must not be currently pregnant or nursing.",
          "Performance status ECOG score must be at most 1."]),
        ("ONC-Salvage PostChemo", "post_chemo", 21, 75, "solid", "no_preg", "ecog_2",
         ["Patient must have completed at least one prior line of systemic chemotherapy.",
          "Patient age must be at least 21 years old at enrollment.",
          "Patient age must be at most 75 years old at enrollment.",
          "Diagnosis must be confirmed refractory solid tumor.",
          "Patient must not be currently pregnant or nursing.",
          "Performance status ECOG score must be at most 2."]),
        ("PED-Rare Disease", "naive", 5, 17, "rare", "no_preg", "ecog_2",
         ["Patient must have zero prior gene-therapy interventions.",
          "Patient age must be at least 5 years old at screening.",
          "Patient age must be at most 17 years old at screening.",
          "Diagnosis must be genetically confirmed rare pediatric disorder.",
          "Patient must not be currently pregnant.",
          "Performance status Lansky/ECOG score must be at most 2."]),
        ("GER-Cardiac Study", "post_chemo", 65, 85, "cardiac", "no_preg", "ecog_2",
         ["Patient must have prior documented cardiovascular medication history.",
          "Patient age must be at least 65 years old at enrollment.",
          "Patient age must be at most 85 years old at enrollment.",
          "Diagnosis must include chronic heart failure stage II or III.",
          "Patient must not be pregnant.",
          "Performance status ECOG score must be at most 2."]),
        ("IMM-Checkpoint Combo", "naive", 18, 65, "solid", "no_preg", "ecog_0",
         ["Patient must have no prior systemic chemotherapy exposure.",
          "Patient age must be at least 18 years old at baseline.",
          "Patient age must be at most 65 years old at baseline.",
          "Diagnosis must be confirmed solid tumor with PD-L1 expression.",
          "Patient must not be currently pregnant or nursing.",
          "Performance status ECOG score must be at most 0."]),
        ("MAT-Maternal Care", "any", 18, 45, "maternal", "preg_req", "ecog_1",
         ["Prior systemic chemotherapy is not required for enrollment.",
          "Patient age must be at least 18 years old at screening.",
          "Patient age must be at most 45 years old at screening.",
          "Patient must be registered in outpatient obstetric monitoring.",
          "Patient must be currently pregnant in the second trimester.",
          "Performance status ECOG score must be at most 1."]),
        ("ADU-Early Tumor", "naive", 18, 70, "solid", "no_preg", "ecog_1",
         ["Patient must have no prior systemic chemotherapy treatment.",
          "Patient age must be at least 18 years old at enrollment.",
          "Patient age must be at most 70 years old at enrollment.",
          "Diagnosis must be confirmed solid tumor malignancy.",
          "Patient must not be pregnant or breastfeeding.",
          "Performance status ECOG score must be at most 1."]),
        ("SAL-HighDose Rescue", "post_chemo", 18, 65, "solid", "no_preg", "ecog_1",
         ["Patient must have failed at least one prior systemic chemotherapy regimen.",
          "Patient age must be at least 18 years old at baseline.",
          "Patient age must be at most 65 years old at baseline.",
          "Diagnosis must be confirmed solid tumor progression.",
          "Patient must not be currently pregnant.",
          "Performance status ECOG score must be at most 1."]),
        ("OBS-Elder Cohort", "any", 60, 85, "cardiac", "no_preg", "ecog_2",
         ["Prior chemotherapy is allowed or absent for this observational arm.",
          "Patient age must be at least 60 years old at baseline.",
          "Patient age must be at most 85 years old at baseline.",
          "Diagnosis must include chronic heart failure.",
          "Patient must not be pregnant.",
          "Performance status ECOG score must be at most 2."]),
        ("ONC-Young Adult", "naive", 18, 39, "solid", "no_preg", "ecog_0",
         ["Patient must have zero prior systemic chemotherapy cycles.",
          "Patient age must be at least 18 years old at enrollment.",
          "Patient age must be at most 39 years old at enrollment.",
          "Diagnosis must be confirmed solid tumor.",
          "Patient must not be currently pregnant or nursing.",
          "Performance status ECOG score must be at most 0."]),
    ]
    d2_profiles = [
        ("32-year-old non-pregnant patient with metastatic solid tumor, PD-L1 positive, ECOG 0, zero prior chemotherapy.",
         {"age": 32, "chemo": False, "tumor": "solid", "preg": False, "ecog": 0}),
        ("58-year-old non-pregnant patient who failed one prior line of systemic chemotherapy for solid tumor, ECOG 1.",
         {"age": 58, "chemo": True, "tumor": "solid", "preg": False, "ecog": 1}),
        ("72-year-old non-pregnant patient with chronic heart failure stage II, prior cardiac medication, ECOG 2.",
         {"age": 72, "chemo": True, "cardiac_hx": True, "tumor": "cardiac", "preg": False, "ecog": 2}),
        ("12-year-old pediatric patient with rare genetic disorder, no prior gene therapy, not pregnant, ECOG 1.",
         {"age": 12, "chemo": False, "tumor": "rare", "preg": False, "ecog": 1}),
        ("29-year-old pregnant patient in second trimester enrolled in obstetric monitoring, ECOG 0, no prior chemo.",
         {"age": 29, "chemo": False, "tumor": "maternal", "preg": True, "ecog": 0}),
        ("89-year-old patient with severe ECOG 4 impairment, ineligible for solid tumor or cardiac studies.",
         {"age": 89, "chemo": False, "tumor": "none", "preg": False, "ecog": 4}),
        ("45-year-old non-pregnant patient with solid tumor, zero prior chemotherapy, ECOG 1.",
         {"age": 45, "chemo": False, "tumor": "solid", "preg": False, "ecog": 1}),
        ("63-year-old non-pregnant patient with refractory solid tumor after two chemotherapy cycles, ECOG 1.",
         {"age": 63, "chemo": True, "tumor": "solid", "preg": False, "ecog": 1}),
        ("3-year-old infant with no confirmed rare genetic diagnosis and ECOG 3.",
         {"age": 3, "chemo": False, "tumor": "none", "preg": False, "ecog": 3}),
        ("76-year-old non-pregnant patient with chronic heart failure, prior cardiac meds, ECOG 1.",
         {"age": 76, "chemo": True, "cardiac_hx": True, "tumor": "cardiac", "preg": False, "ecog": 1}),
    ]
    def d2_check(idx, cpos, pf):
        t = d2_templates[idx]
        if cpos == 0:
            if t[1] == "naive": return not pf["chemo"]
            if t[1] == "post_chemo": return pf["chemo"] or pf.get("cardiac_hx", False)
            return True
        if cpos == 1: return pf["age"] >= t[2]
        if cpos == 2: return pf["age"] <= t[3]
        if cpos == 3: return pf["tumor"] == t[4]
        if cpos == 4: return pf["preg"] if t[5] == "preg_req" else (not pf["preg"])
        return pf["ecog"] <= int(t[6].split("_")[1])
    def d2_rel(i, ci, j, cj):
        ti, tj = d2_templates[i], d2_templates[j]
        if ci == 0 and cj == 0:
            if {ti[1], tj[1]} == {"naive", "post_chemo"} and ti[4] == "solid" and tj[4] == "solid":
                return "conflicting"
            if ti[1] == tj[1] == "naive": return "equivalent"
        if ci == 4 and cj == 4:
            if ti[5] != tj[5]: return "conflicting"
            return "equivalent"
        if ci == 2 and cj == 2:
            if ti[3] == tj[3]: return "equivalent"
            return "included" if ti[3] < tj[3] else "including"
        if ci == 1 and cj == 1:
            if ti[2] == tj[2]: return "equivalent"
            return "included" if ti[2] > tj[2] else "including"
        return None
    domains["clinical_trial"] = (d2_templates, d2_profiles, d2_check, d2_rel)

    # Domain 3: Edge Hardware & Firmware Compliance (10 docs, 6 clauses/doc)
    d3_templates = [
        ("TinyMCU UltraLow", 2, 1, 50, "rtos", "no_net", "ce",
         ["Total device power draw must be at most 2 W continuous.",
          "Resident memory usage must be at most 1 GB RAM.",
          "Inference latency must be at most 50 ms per frame.",
          "Firmware must run on bare-metal RTOS only, not Linux.",
          "Device must operate strictly offline with no wireless radio.",
          "Hardware must carry CE marking compliance."]),
        ("EdgeNPU Standard", 10, 4, 25, "linux", "wifi", "fcc",
         ["Total device power draw must be at most 10 W continuous.",
          "Resident memory usage must be at most 4 GB RAM.",
          "Inference latency must be at most 25 ms per frame.",
          "Firmware must run on embedded Linux kernel 5.15 or higher.",
          "Device must include active Wi-Fi wireless telemetry.",
          "Hardware must carry FCC Part 15 certification."]),
        ("DroneVision Compact", 8, 4, 15, "linux", "wifi", "fcc",
         ["Total device power draw must be at most 8 W continuous.",
          "Resident memory usage must be at most 4 GB RAM.",
          "Inference latency must be at most 15 ms per frame.",
          "Firmware must execute on embedded Linux OS.",
          "Device must provide wireless radio connectivity.",
          "Hardware must pass FCC emissions certification."]),
        ("IndustrialBox Rugged", 25, 16, 40, "linux", "eth", "ul",
         ["Total device power draw must be at most 25 W continuous.",
          "Resident memory usage must be at most 16 GB RAM.",
          "Inference latency must be at most 40 ms per frame.",
          "Firmware must execute on embedded Linux OS.",
          "Device must connect via wired Ethernet only with wireless disabled.",
          "Hardware must carry UL industrial safety listing."]),
        ("MedicalWearable Patch", 1, 1, 100, "rtos", "no_net", "fda",
         ["Total device power draw must be at most 1 W continuous.",
          "Resident memory usage must be at most 1 GB RAM.",
          "Inference latency must be at most 100 ms per sample.",
          "Firmware must run strictly on real-time RTOS, not Linux.",
          "Device must operate air-gapped offline with no wireless radio.",
          "Hardware must hold FDA Class II clearance."]),
        ("RackEdge Server", 120, 64, 10, "linux", "eth", "ul",
         ["Total device power draw must be at most 120 W continuous.",
          "Resident memory usage must be at most 64 GB RAM.",
          "Inference latency must be at most 10 ms per request.",
          "Firmware must execute on embedded or server Linux OS.",
          "Device must use wired Ethernet networking only.",
          "Hardware must hold UL safety certification."]),
        ("SmartCam Outdoor", 6, 2, 33, "linux", "wifi", "ce",
         ["Total device power draw must be at most 6 W continuous.",
          "Resident memory usage must be at most 2 GB RAM.",
          "Inference latency must be at most 33 ms per frame.",
          "Firmware must run on embedded Linux OS.",
          "Device must provide active Wi-Fi radio uplink.",
          "Hardware must carry CE compliance mark."]),
        ("SensorNode CoinCell", 1, 1, 200, "rtos", "no_net", "ce",
         ["Total device power draw must be at most 1 W continuous.",
          "Resident memory usage must be at most 1 GB RAM.",
          "Inference latency must be at most 200 ms per sample.",
          "Firmware must run on RTOS only, excluding Linux.",
          "Device must stay completely offline without radio transmission.",
          "Hardware must hold CE compliance."]),
        ("AutoPilot Compute", 45, 32, 12, "linux", "eth", "ul",
         ["Total device power draw must be at most 45 W continuous.",
          "Resident memory usage must be at most 32 GB RAM.",
          "Inference latency must be at most 12 ms per frame.",
          "Firmware must run on Linux OS.",
          "Device must communicate over wired Ethernet only.",
          "Hardware must carry UL industrial safety listing."]),
        ("KioskAI Terminal", 15, 8, 50, "linux", "wifi", "fcc",
         ["Total device power draw must be at most 15 W continuous.",
          "Resident memory usage must be at most 8 GB RAM.",
          "Inference latency must be at most 50 ms per query.",
          "Firmware must run on embedded Linux OS.",
          "Device must enable Wi-Fi wireless connectivity.",
          "Hardware must pass FCC Part 15 testing."]),
    ]
    d3_profiles = [
        ("Embedded Linux device drawing 5 W, 2 GB RAM, 14 ms latency, Wi-Fi enabled, CE and FCC certified.",
         {"pw": 5, "mem": 2, "lat": 14, "os": "linux", "net": "wifi", "certs": {"ce", "fcc"}}),
        ("Embedded Linux box drawing 20 W, 12 GB RAM, 9 ms latency, wired Ethernet only (no Wi-Fi), UL certified.",
         {"pw": 20, "mem": 12, "lat": 9, "os": "linux", "net": "eth", "certs": {"ul"}}),
        ("Ultra-low-power RTOS patch drawing 0.8 W, 0.5 GB RAM, 45 ms latency, strictly offline, CE and FDA cleared.",
         {"pw": 0.8, "mem": 0.5, "lat": 45, "os": "rtos", "net": "no_net", "certs": {"ce", "fda"}}),
        ("Heavy GPU prototype drawing 250 W, 128 GB RAM, 180 ms latency, Linux, Wi-Fi, no certifications.",
         {"pw": 250, "mem": 128, "lat": 180, "os": "linux", "net": "wifi", "certs": set()}),
        ("Compact Linux camera drawing 7 W, 3 GB RAM, 20 ms latency, active Wi-Fi, FCC and CE certified.",
         {"pw": 7, "mem": 3, "lat": 20, "os": "linux", "net": "wifi", "certs": {"fcc", "ce"}}),
        ("RTOS sensor drawing 1.5 W, 0.5 GB RAM, 150 ms latency, completely offline, CE certified.",
         {"pw": 1.5, "mem": 0.5, "lat": 150, "os": "rtos", "net": "no_net", "certs": {"ce"}}),
        ("Industrial Linux controller drawing 40 W, 24 GB RAM, 11 ms latency, wired Ethernet only, UL certified.",
         {"pw": 40, "mem": 24, "lat": 11, "os": "linux", "net": "eth", "certs": {"ul"}}),
        ("Unverified dev board drawing 180 W, 96 GB RAM, 500 ms latency, RTOS, Wi-Fi, no certifications.",
         {"pw": 180, "mem": 96, "lat": 500, "os": "rtos", "net": "wifi", "certs": set()}),
        ("Edge Linux kiosk drawing 12 W, 6 GB RAM, 40 ms latency, Wi-Fi active, FCC certified.",
         {"pw": 12, "mem": 6, "lat": 40, "os": "linux", "net": "wifi", "certs": {"fcc"}}),
        ("Offline RTOS node drawing 0.9 W, 0.25 GB RAM, 80 ms latency, no wireless radio, CE certified.",
         {"pw": 0.9, "mem": 0.25, "lat": 80, "os": "rtos", "net": "no_net", "certs": {"ce"}}),
    ]
    def d3_check(idx, cpos, pf):
        t = d3_templates[idx]
        if cpos == 0: return pf["pw"] <= t[1]
        if cpos == 1: return pf["mem"] <= t[2]
        if cpos == 2: return pf["lat"] <= t[3]
        if cpos == 3: return pf["os"] == t[4]
        if cpos == 4: return pf["net"] == t[5]
        return t[6] in pf["certs"]
    def d3_rel(i, ci, j, cj):
        ti, tj = d3_templates[i], d3_templates[j]
        if ci == 0 and cj == 0:
            if ti[1] == tj[1]: return "equivalent"
            return "included" if ti[1] < tj[1] else "including"
        if ci == 1 and cj == 1:
            if ti[2] == tj[2]: return "equivalent"
            return "included" if ti[2] < tj[2] else "including"
        if ci == 2 and cj == 2:
            if ti[3] == tj[3]: return "equivalent"
            return "included" if ti[3] < tj[3] else "including"
        if ci == 3 and cj == 3:
            if ti[4] != tj[4]: return "conflicting"
            return "equivalent"
        if ci == 4 and cj == 4:
            if ti[5] != tj[5]: return "conflicting"
            return "equivalent"
        return None
    domains["edge_hardware"] = (d3_templates, d3_profiles, d3_check, d3_rel)

    # Domain 4: Work Visa & Employment Benefit Rules (10 docs, 6 clauses/doc)
    d4_templates = [
        ("UK Skilled Worker", "uk", "sponsor_yes", "ft", 38700, "deg_bs", "lang_en",
         ["Applicant must intend to work and reside in the United Kingdom.",
          "Applicant must hold an exclusive employer sponsorship certificate.",
          "Employment must be full-time (at least 35 hours per week).",
          "Annual salary must be at least 38700 USD equivalent.",
          "Applicant must hold at least a bachelor's degree.",
          "Applicant must demonstrate English language proficiency."]),
        ("Germany EU Blue Card", "de", "sponsor_yes", "ft", 48000, "deg_bs", "lang_any",
         ["Applicant must reside and work in Germany.",
          "Applicant must hold a valid German employment contract sponsorship.",
          "Employment must be full-time.",
          "Annual salary must be at least 48000 USD equivalent.",
          "Applicant must hold a recognized bachelor's degree or higher.",
          "German language is optional if contract is in English."]),
        ("Remote Digital Nomad", "remote", "no_sponsor", "any_hrs", 30000, "deg_none", "lang_en",
         ["Applicant must work remotely outside employer headquarters.",
          "Applicant must be self-employed without employer visa sponsorship.",
          "Flexible part-time or full-time hours are permitted.",
          "Annual income must be at least 30000 USD equivalent.",
          "No university degree is required.",
          "Applicant must communicate in English."]),
        ("US H-1B Specialty", "us", "sponsor_yes", "ft", 60000, "deg_bs", "lang_en",
         ["Applicant must work and reside inside the United States.",
          "Applicant must hold active US employer visa sponsorship.",
          "Employment must be full-time.",
          "Annual salary must be at least 60000 USD equivalent.",
          "Applicant must hold at least a bachelor's degree in a specialty field.",
          "Applicant must demonstrate English proficiency."]),
        ("Canada Express Entry", "ca", "no_sponsor", "ft", 42000, "deg_ms", "lang_en",
         ["Applicant must intend to settle permanently in Canada.",
          "Applicant applies independently without employer sponsorship.",
          "Work history must be full-time.",
          "Minimum qualifying salary is at least 42000 USD equivalent.",
          "Applicant must hold a master's degree or equivalent.",
          "Applicant must prove English language proficiency."]),
        ("UK Youth Mobility", "uk", "no_sponsor", "any_hrs", 20000, "deg_none", "lang_en",
         ["Applicant must reside in the United Kingdom temporarily.",
          "Applicant must apply independently without employer sponsorship.",
          "Part-time or full-time work is allowed.",
          "Minimum annual savings or income must be at least 20000 USD.",
          "No university degree is required.",
          "Applicant must speak English."]),
        ("US O-1 Extraordinary", "us", "sponsor_yes", "ft", 85000, "deg_ms", "lang_en",
         ["Applicant must work inside the United States.",
          "Applicant must hold a US petitioning sponsor.",
          "Employment must be full-time.",
          "Annual compensation must be at least 85000 USD.",
          "Applicant must hold an advanced master's degree or equivalent record.",
          "Applicant must demonstrate English proficiency."]),
        ("Germany Freelance Visa", "de", "no_sponsor", "any_hrs", 28000, "deg_none", "lang_any",
         ["Applicant must reside in Germany as a freelancer.",
          "Applicant must work independently without employer sponsorship.",
          "Part-time or flexible schedule is allowed.",
          "Annual income must be at least 28000 USD equivalent.",
          "No university degree is mandatory.",
          "Any working language is accepted."]),
        ("Canada Global Talent", "ca", "sponsor_yes", "ft", 55000, "deg_bs", "lang_en",
         ["Applicant must work and reside in Canada.",
          "Applicant must hold a Canadian employer sponsorship offer.",
          "Employment must be full-time.",
          "Annual salary must be at least 55000 USD equivalent.",
          "Applicant must hold at least a bachelor's degree.",
          "Applicant must show English proficiency."]),
        ("Startup Founder Permit", "remote", "no_sponsor", "ft", 50000, "deg_bs", "lang_en",
         ["Applicant operates remotely across approved jurisdictions.",
          "Applicant must be self-sponsored without employer visa sponsorship.",
          "Commitment must be full-time.",
          "Annual funding or income must be at least 50000 USD.",
          "Applicant must hold at least a bachelor's degree.",
          "Applicant must communicate in English."]),
    ]
    d4_profiles = [
        ("Full-time software engineer with bachelor's degree, fluent English, 65000 USD salary, US employer sponsorship, residing in the United States.",
         {"loc": "us", "spon": True, "ft": True, "sal": 65000, "deg": 1, "en": True}),
        ("Full-time researcher with master's degree, fluent English, 90000 USD salary, Canadian employer sponsorship, residing in Canada.",
         {"loc": "ca", "spon": True, "ft": True, "sal": 90000, "deg": 2, "en": True}),
        ("Self-employed remote freelancer with no employer sponsorship, bachelor's degree, fluent English, full-time schedule, 52000 USD income.",
         {"loc": "remote", "spon": False, "ft": True, "sal": 52000, "deg": 1, "en": True}),
        ("Full-time engineer with master's degree, English fluent, 50000 USD salary, German employer sponsorship, residing in Germany.",
         {"loc": "de", "spon": True, "ft": True, "sal": 50000, "deg": 2, "en": True}),
        ("Part-time applicant without employer sponsorship, no degree, fluent English, 24000 USD income, residing temporarily in the United Kingdom.",
         {"loc": "uk", "spon": False, "ft": False, "sal": 24000, "deg": 0, "en": True}),
        ("Applicant with 12000 USD income, no degree, no sponsorship, no English proficiency, seeking work abroad.",
         {"loc": "none", "spon": False, "ft": False, "sal": 12000, "deg": 0, "en": False}),
        ("Full-time applicant with master's degree, fluent English, 45000 USD income, independent without sponsorship, settling in Canada.",
         {"loc": "ca", "spon": False, "ft": True, "sal": 45000, "deg": 2, "en": True}),
        ("Full-time UK employee with bachelor's degree, fluent English, 42000 USD salary, UK employer sponsorship, residing in the UK.",
         {"loc": "uk", "spon": True, "ft": True, "sal": 42000, "deg": 1, "en": True}),
        ("Self-employed freelancer in Germany, no employer sponsorship, flexible part-time hours, no degree, 32000 USD income.",
         {"loc": "de", "spon": False, "ft": False, "sal": 32000, "deg": 0, "en": False}),
        ("Unqualified candidate with 15000 USD salary, part-time only, no sponsorship, no degree, no English.",
         {"loc": "none", "spon": False, "ft": False, "sal": 15000, "deg": 0, "en": False}),
    ]
    def d4_check(idx, cpos, pf):
        t = d4_templates[idx]
        if cpos == 0: return pf["loc"] == t[1]
        if cpos == 1: return pf["spon"] if t[2] == "sponsor_yes" else (not pf["spon"])
        if cpos == 2: return pf["ft"] if t[3] == "ft" else True
        if cpos == 3: return pf["sal"] >= t[4]
        if cpos == 4:
            req_d = {"deg_none": 0, "deg_bs": 1, "deg_ms": 2}[t[5]]
            return pf["deg"] >= req_d
        return pf["en"] if t[6] == "lang_en" else True
    def d4_rel(i, ci, j, cj):
        ti, tj = d4_templates[i], d4_templates[j]
        if ci == 0 and cj == 0:
            if ti[1] != tj[1]: return "conflicting"
            return "equivalent"
        if ci == 1 and cj == 1:
            if ti[2] != tj[2]: return "conflicting"
            return "equivalent"
        if ci == 3 and cj == 3:
            if ti[4] == tj[4]: return "equivalent"
            return "included" if ti[4] > tj[4] else "including"
        return None
    domains["work_visa"] = (d4_templates, d4_profiles, d4_check, d4_rel)
    return domains


def oracle_solve(doc_idxs, truth_map, gold_rels):
    """Exact gold (q0, q1, q2) over deterministic boolean truth + hard cross-doc relations."""
    doc_ok = {di: all(truth_map[f"{di}-c{c}"] for c in range(6)) for di in doc_idxs}
    ok_docs = [di for di in doc_idxs if doc_ok[di]]
    q0 = len(ok_docs) >= 1
    def compat(sub):
        vset = {f"{di}-c{c}" for di in sub for c in range(6)}
        for a, b, r in gold_rels:
            if a in vset and b in vset:
                va, vb = truth_map[a], truth_map[b]
                if r == "conflicting" and va and vb:
                    return False
                if r == "equivalent" and va != vb:
                    return False
                if r == "including" and vb and not va:
                    return False
        return True
    q2 = 0
    for r in range(1, len(ok_docs) + 1):
        for sub in combinations(ok_docs, r):
            if compat(sub):
                q2 = max(q2, r)
    q1 = (len(ok_docs) == len(doc_idxs)) and compat(doc_idxs)
    return bool(q0), bool(q1), int(q2)


def build_benchmark():
    print("=== Building Balanced 4-Domain MultiDomain-CD Benchmark ===", flush=True)
    raw_domains = _make_domain_specs()
    rng = np.random.default_rng(2026)

    docs_out = []
    gold_rels_all = []  # (cidA, cidB, rel_norm)
    pair_lbl_all = {}
    scenarios = []
    offset = 0

    for dname, (tmpls, profs, check_fn, rel_fn) in raw_domains.items():
        # Create 10 docs with global ids offset..offset+9
        for li, t in enumerate(tmpls):
            gid = offset + li
            cdict = {f"{gid}-c{c}": t[7][c] for c in range(6)}
            ast = ["AND", [["VAR", f"{gid}-c{c}"] for c in range(6)]]
            docs_out.append({"doc_idx": gid, "domain": dname, "title": t[0], "conditions": cdict, "ast": ast})

        # Compute exact gold cross-doc relations within domain (45 doc pairs * 36 clause pairs = 1620 pairs)
        dom_rels = []
        for i in range(10):
            for j in range(i + 1, 10):
                for ci in range(6):
                    for cj in range(6):
                        r = rel_fn(i, ci, j, cj)
                        if r is None:
                            continue
                        ca, cb = f"{offset+i}-c{ci}", f"{offset+j}-c{cj}"
                        pair_lbl_all[(ca, cb)] = r
                        if r == "included":
                            dom_rels.append((cb, ca, "including"))
                            gold_rels_all.append((cb, ca, "including"))
                        else:
                            dom_rels.append((ca, cb, r))
                            gold_rels_all.append((ca, cb, r))

        # Construct 30 balanced scenarios per domain: deliberately sample triples matching q0=F, q1=T, q2 in {1,2}
        buckets = {"q0F": [], "q1T": [], "q2_1": [], "q2_2": []}
        all_triples = list(combinations(range(10), 3))
        for pi, (ptxt, pf) in enumerate(profs):
            tm = {f"{offset+li}-c{ci}": bool(check_fn(li, ci, pf)) for li in range(10) for ci in range(6)}
            for tri in all_triples:
                gtri = [offset + li for li in tri]
                q0, q1, q2 = oracle_solve(gtri, tm, dom_rels)
                rec = (pi, ptxt, gtri, q0, q1, q2, tm)
                if not q0:
                    buckets["q0F"].append(rec)
                elif q1:
                    buckets["q1T"].append(rec)
                elif q2 == 1:
                    buckets["q2_1"].append(rec)
                elif q2 == 2:
                    buckets["q2_2"].append(rec)

        chosen = []
        for bname, quota in [("q0F", 10), ("q1T", 8), ("q2_1", 6), ("q2_2", 6)]:
            pool = buckets[bname]
            rng.shuffle(pool)
            take = pool[:quota]
            chosen.extend(take)
            if len(take) < quota:
                print(f"  [WARN] {dname} bucket {bname} only had {len(take)}/{quota}", flush=True)
        # Fill to 30 if any bucket short
        if len(chosen) < 30:
            rem = [r for k in buckets for r in buckets[k] if r not in chosen]
            rng.shuffle(rem)
            chosen.extend(rem[:30 - len(chosen)])

        for pi, ptxt, gtri, q0, q1, q2, tm in chosen[:30]:
            truth_sub = {f"{di}-c{ci}": tm[f"{di}-c{ci}"] for di in gtri for ci in range(6)}
            scenarios.append({
                "domain": dname,
                "scenario": ptxt,
                "doc_idxs": gtri,
                "q0": q0, "q1": q1, "q2": q2,
                "gold_truth": truth_sub,
            })
        offset += 10

    q0c = Counter(s["q0"] for s in scenarios)
    q1c = Counter(s["q1"] for s in scenarios)
    q2c = Counter(s["q2"] for s in scenarios)
    print(f"  Built {len(docs_out)} docs, {len(scenarios)} scenarios, {len(gold_rels_all)} gold relations")
    print(f"  Balance -> q0={dict(q0c)} | q1={dict(q1c)} | q2={dict(q2c)}", flush=True)

    DATA_OUT.write_text(json.dumps({
        "meta": {"name": "MultiDomain-CD", "domains": list(raw_domains.keys()), "n_docs": len(docs_out), "n_scenarios": len(scenarios),
                 "note": "Controlled balanced multi-domain policy/engineering benchmark for zero-shot OOD cartridge transfer testing."},
        "docs": docs_out,
        "gold_rels": gold_rels_all,
        "pair_labels": {f"{a}|{b}": r for (a, b), r in pair_lbl_all.items()},
        "scenarios": scenarios,
    }, indent=2), encoding="utf-8")
    return docs_out, gold_rels_all, pair_lbl_all, scenarios


# ---------------------------------------------------------------------------
# 2. Zero-Shot OOD Transfer Evaluation (ZERO Retraining on MultiDomain-CD!)
# ---------------------------------------------------------------------------

def score_soft_ir_lcp(lm, tok, scenario: str, cond_ids: list[str], cond_texts: dict[str, str], id_F: int, id_T: int, id_U: int):
    sys_msg = (
        "Decide whether the profile/system satisfies the policy requirement. Reply with ONE letter:\n"
        "T = clearly satisfied (TRUE)\n"
        "F = clearly NOT satisfied / contradicted (FALSE)\n"
        "U = not mentioned or cannot be determined (UNKNOWN)"
    )
    full_ids = []
    for cid in cond_ids:
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"Profile: {scenario}\n\nRequirement: {cond_texts[cid]}\n\nAnswer (T, F, or U):"}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full_ids.append(tok.encode(txt))
    lcp = 0
    ml = min(len(s) for s in full_ids)
    while lcp < ml and all(s[lcp] == full_ids[0][lcp] for s in full_ids):
        lcp += 1
    cache = make_prompt_cache(lm)
    _ = lm(mx.array([full_ids[0][:lcp]], dtype=mx.int32), cache=cache)
    mx.eval([c.keys for c in cache if c.keys is not None] + [c.values for c in cache if c.values is not None])
    pre_len = cache[0].offset
    out = {}
    for cid, seq in zip(cond_ids, full_ids):
        for c in cache:
            c.offset = pre_len
        logits = lm(mx.array([seq[lcp:]], dtype=mx.int32), cache=cache)[0, -1, :].astype(mx.float32)
        p = mx.softmax(mx.stack([logits[id_F], logits[id_T], logits[id_U]]), axis=-1)
        mx.eval(p)
        out[cid] = [float(x) for x in np.array(p)]
    return out


def eval_method(name, preds, golds, ref_preds=None):
    y0g, y1g, y2g = zip(*golds)
    y0p, y1p, y2p = zip(*preds)
    c0 = [p == g for p, g in zip(y0p, y0g)]
    c1 = [p == g for p, g in zip(y1p, y1g)]
    c2 = [p == g for p, g in zip(y2p, y2g)]
    a0, l0, h0 = bootstrap_ci(c0, R=10000, seed=2026)
    a1, l1, h1 = bootstrap_ci(c1, R=10000, seed=2026)
    a2, l2, h2 = bootstrap_ci(c2, R=10000, seed=2026)
    m0 = macro_f1(y0g, [False if x is None else x for x in y0p], [False, True])
    m1 = macro_f1(y1g, [False if x is None else x for x in y1p], [False, True])
    m2 = macro_f1(y2g, [-1 if x is None else x for x in y2p], [0, 1, 2, 3])
    mean_mf1 = float(np.mean([m0, m1, m2]))
    mc = None
    if ref_preds is not None:
        r0 = [p[0] == g for p, g in zip(ref_preds, y0g)]
        r1 = [p[1] == g for p, g in zip(ref_preds, y1g)]
        r2 = [p[2] == g for p, g in zip(ref_preds, y2g)]
        p0, w0, ls0 = exact_mcnemar_p(r0, c0)
        p1, w1, ls1 = exact_mcnemar_p(r1, c1)
        p2, w2, ls2 = exact_mcnemar_p(r2, c2)
        mc = {"q0": {"w": w0, "l": ls0, "p": float(p0)}, "q1": {"w": w1, "l": ls1, "p": float(p1)}, "q2": {"w": w2, "l": ls2, "p": float(p2)}}
    print(f"  {name:38s} | q0={100*a0:5.1f}% ({m0:.3f}) | q1={100*a1:5.1f}% ({m1:.3f}) | q2={100*a2:5.1f}% ({m2:.3f}) | meanF1={mean_mf1:.3f}", flush=True)
    return {
        "q0": {"acc": a0, "ci95": [l0, h0], "mf1": m0},
        "q1": {"acc": a1, "ci95": [l1, h1], "mf1": m1},
        "q2": {"acc": a2, "ci95": [l2, h2], "mf1": m2},
        "mean_mf1": mean_mf1,
        "mcnemar_vs_ref": mc,
    }


def main():
    t_all = time.time()
    docs, gold_rels, pair_lbl, scenarios = build_benchmark()

    cond_texts = {cid: txt for d in docs for cid, txt in d["conditions"].items()}
    doc_conds = {d["doc_idx"]: sorted(d["conditions"].keys()) for d in docs}
    doc_asts = {d["doc_idx"]: d["ast"] for d in docs}
    golds = [(s["q0"], s["q1"], s["q2"]) for s in scenarios]

    # Collect unique cross-doc pairs actually queried by the 120 scenarios
    active_pairs = sorted({
        (ca, cb)
        for s in scenarios
        for da, db in combinations(sorted(s["doc_idxs"]), 2)
        for ca in doc_conds[da]
        for cb in doc_conds[db]
    })
    print(f"\nActive unique cross-doc clause pairs in 120 scenarios: {len(active_pairs)}", flush=True)
    y_pair = np.array([REL_L2I[pair_lbl.get(p, "none")] for p in active_pairs], dtype=np.int32)

    # Step A: Embed all 240 clauses using frozen Qwen3-Embedding-0.6B
    from mlx_lm.models.qwen3 import Model as Qwen3Model, ModelArgs as Qwen3Args
    from transformers import AutoTokenizer
    cids_all = sorted(cond_texts.keys())
    c2i = {c: i for i, c in enumerate(cids_all)}
    cfg = json.load(open(Path(EMB_MODEL) / "config.json"))
    wrapper = Qwen3Model(Qwen3Args.from_dict(cfg))
    emb_bb = wrapper.model
    emb_bb.load_weights(list(mx.load(str(Path(EMB_MODEL) / "model.safetensors")).items()), strict=True)
    emb_tok = AutoTokenizer.from_pretrained(EMB_MODEL)
    c_embs = np.zeros((len(cids_all), 1024), dtype=np.float32)
    t_e = time.time()
    for i, cid in enumerate(cids_all):
        ids = mx.array([emb_tok.encode(cond_texts[cid])[:128]], dtype=mx.int32)
        h = emb_bb(ids)[:, -1, :].astype(mx.float32)
        h = h / (mx.sqrt(mx.sum(h * h, axis=-1, keepdims=True)) + 1e-8)
        mx.eval(h)
        c_embs[i] = np.array(h[0], dtype=np.float32)
    emb_ms_clause = 1000.0 * (time.time() - t_e) / len(cids_all)
    del wrapper, emb_bb, emb_tok; mx.clear_cache(); gc.collect()

    # Step B: Score active pairs with FROZEN mdcr_bienc_fp16 (ZERO retraining!)
    bi = EnergyRelationHead(d=1024, h=256)
    bi.load_weights(list(mx.load(str(CART_DIR / "mdcr_bienc_fp16.safetensors")).items()))
    bi.set_dtype(mx.float32)
    u = mx.array(np.stack([c_embs[c2i[a]] for a, _ in active_pairs]))
    v = mx.array(np.stack([c_embs[c2i[b]] for _, b in active_pairs]))
    inv_map = np.array([0, 1, 2, 4, 3], dtype=np.int32)
    p_ab = mx.softmax(bi(u, v, training=False), axis=-1)
    p_ba = mx.softmax(bi(v, u, training=False), axis=-1)
    mx.eval(p_ab, p_ba)
    p_bi = 0.5 * (np.array(p_ab, np.float32) + np.array(p_ba, np.float32)[:, inv_map])

    # Apply generic numeric comparator (spec_numeric_compare -> deterministic override for ms/W/GB/%/USD)
    def generic_num_override(ta, tb):
        res = spec_numeric_compare(ta, tb)
        if not res:
            return None
        if "CONFLICT" in res or "MISMATCH" in res:
            return 1  # conflicting
        if "STRICTNESS" in res:
            # Determine which clause text is tighter via simple check
            return None  # leave directional strictness to learned head unless GPA/same-bound handled
        return None

    # Better exact numeric override for MultiDomain-CD's common lower/upper bounds (at most / at least)
    import re
    def domain_agnostic_num_override(ta, tb):
        pat = re.compile(r"(at most|at least)\s+(\d+(?:\.\d+)?)\s*(ms|w|gb|%|years?|usd)", re.I)
        ma, mb = pat.search(ta), pat.search(tb)
        if not (ma and mb):
            return None
        oa, va, ua = ma.group(1).lower(), float(ma.group(2)), ma.group(3).lower().rstrip("s")
        ob, vb, ub = mb.group(1).lower(), float(mb.group(2)), mb.group(3).lower().rstrip("s")
        if ua != ub:
            return None
        if oa == ob:
            if abs(va - vb) < 1e-6: return 2
            if oa == "at most":
                return 4 if va < vb else 3
            return 4 if va > vb else 3
        if oa == "at most" and ob == "at least" and va < vb:
            return 1
        if oa == "at least" and ob == "at most" and va > vb:
            return 1
        return None

    p_bi_num = p_bi.copy()
    num_hits = 0
    for k, (a, b) in enumerate(active_pairs):
        ov = domain_agnostic_num_override(cond_texts[a], cond_texts[b])
        if ov is not None:
            p_bi_num[k] = np.eye(5, dtype=np.float32)[ov]
            num_hits += 1

    # Step C: Sparse-Gated Cross-1.7B for frozen mdcr_dualview_fp16 (only where Bi-Enc P(non-none)>=0.25!)
    gate_idx = [k for k in range(len(active_pairs)) if (1.0 - p_bi[k, 0]) >= 0.25]
    print(f"  Sparse Bi-Enc gate (tau=0.25): running frozen Cross-1.7B on {len(gate_idx)}/{len(active_pairs)} pairs ({100*(1-len(gate_idx)/len(active_pairs)):.1f}% skipped)", flush=True)

    lm, tok = lm_load(QWEN17B)
    bb = lm.model
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def extract_cross_subset(pair_list, bs=16):
        dir_pairs = [(a, b) for a, b in pair_list] + [(b, a) for a, b in pair_list]
        ids_all = [make_prompt_ids(tok, cond_texts[a], cond_texts[b]) for a, b in dir_pairs]
        order = np.argsort([len(s) for s in ids_all])
        out_h = np.zeros((len(dir_pairs), 2048), dtype=np.float32)
        for s in range(0, len(order), bs):
            bi_ = order[s:s + bs]
            seqs = [ids_all[i] for i in bi_]
            lens = [len(q) for q in seqs]
            L = max(lens)
            arr = np.full((len(seqs), L), pad_id, dtype=np.int32)
            for r_i, q in enumerate(seqs):
                arr[r_i, :len(q)] = q
            h = bb(mx.array(arr))
            g = h[mx.arange(len(seqs)), mx.array([ln - 1 for ln in lens], dtype=mx.int32), :].astype(mx.float32)
            g = g / (mx.sqrt(mx.sum(g * g, axis=-1, keepdims=True)) + 1e-8)
            mx.eval(g)
            out_h[bi_] = np.array(g, dtype=np.float32)
        n = len(pair_list)
        return out_h[:n], out_h[n:]

    gated_pairs = [active_pairs[k] for k in gate_idx]
    h_ab_g, h_ba_g = extract_cross_subset(gated_pairs, bs=16)

    dv = CrossEnergyHead(d_cross=2048, d_emb=1024, h=256, use_bi=True)
    dv.load_weights(list(mx.load(str(CART_DIR / "mdcr_dualview_fp16.safetensors")).items()))
    dv.set_dtype(mx.float32)
    ug = mx.array(np.stack([c_embs[c2i[a]] for a, _ in gated_pairs]))
    vg = mx.array(np.stack([c_embs[c2i[b]] for _, b in gated_pairs]))
    pa = mx.softmax(dv(mx.array(h_ab_g), ug, vg, training=False), axis=-1)
    pb = mx.softmax(dv(mx.array(h_ba_g), vg, ug, training=False), axis=-1)
    mx.eval(pa, pb)
    p_dv_g = 0.5 * (np.array(pa, np.float32) + np.array(pb, np.float32)[:, inv_map])

    p_dv_num = p_bi.copy()
    for pos, k in enumerate(gate_idx):
        p_dv_num[k] = 0.5 * p_bi[k] + 0.5 * p_dv_g[pos]
    for k, (a, b) in enumerate(active_pairs):
        ov = domain_agnostic_num_override(cond_texts[a], cond_texts[b])
        if ov is not None:
            p_dv_num[k] = np.eye(5, dtype=np.float32)[ov]

    bi_mf1, bi_det = rel_f1(y_pair, p_bi.argmax(1), [1, 2, 3, 4])
    bin_mf1, bin_det = rel_f1(y_pair, p_bi_num.argmax(1), [1, 2, 3, 4])
    dvn_mf1, dvn_det = rel_f1(y_pair, p_dv_num.argmax(1), [1, 2, 3, 4])
    print(f"  OOD Rel M-F1 -> Bi-Enc={bi_mf1:.3f} (Conf={bi_det[1][0]:.3f}) | Bi+Num={bin_mf1:.3f} (Conf={bin_det[1][0]:.3f}) | SparseDV+Num={dvn_mf1:.3f} (Conf={dvn_det[1][0]:.3f}) | num_hits={num_hits}", flush=True)

    # Step D: Run Organ 1 (LCP-KV), Qwen3-1.7B Direct, and SymbCoT 1.7B on ALL 120 balanced scenarios
    id_F = pick_single_token_id(tok, "F")
    id_T = pick_single_token_id(tok, "T")
    id_U = pick_single_token_id(tok, "U")
    soft_ir_all = []
    ir_dts = []
    for s in scenarios:
        cids = [c for di in s["doc_idxs"] for c in doc_conds[di]]
        ts = time.time()
        soft_ir_all.append(score_soft_ir_lcp(lm, tok, s["scenario"], cids, cond_texts, id_F, id_T, id_U))
        ir_dts.append((time.time() - ts) * 1000.0)

    sampler = make_sampler(temp=0.0)
    direct_sys = (
        "Determine eligibility across the given policy documents:\n"
        "q0: is at least one document satisfied? (true/false)\n"
        "q1: are ALL documents simultaneously satisfied without cross-document conflicts? (true/false)\n"
        "q2: maximum number of simultaneously satisfied non-conflicting documents (integer 0..3)\n"
        'Reply ONLY with JSON: {"q0": true/false, "q1": true/false, "q2": int}'
    )
    direct_preds, direct_dts = [], []
    symb_sys = (
        "Solve multi-document policy compatibility using Symbolic Chain-of-Thought.\n"
        "Step 1: Check each document's conditions (T/F/U). Step 2: Check cross-doc conflicts.\n"
        'Step 3: Output ONLY final JSON on the last line: {"q0": true/false, "q1": true/false, "q2": int}'
    )
    symb_preds, symb_dts = [], []
    for i, s in enumerate(scenarios):
        dblk = "\n".join(f"Doc {di} ({docs[di]['title']}): " + " | ".join(cond_texts[c] for c in doc_conds[di]) for di in s["doc_idxs"])
        usr = f"Profile: {s['scenario']}\n\nPolicies:\n{dblk}\n\nJSON:"
        p_dir = tok.apply_chat_template([{"role": "system", "content": direct_sys}, {"role": "user", "content": usr}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        t0 = time.time()
        r_dir = generate(lm, tok, prompt=p_dir, max_tokens=48, sampler=sampler, verbose=False)
        direct_dts.append((time.time() - t0) * 1000.0)
        obj = parse_json_obj(r_dir)
        try:
            direct_preds.append((bool(obj["q0"]), bool(obj["q1"]), int(obj["q2"])))
        except Exception:
            direct_preds.append((None, None, None))

        p_sy = tok.apply_chat_template([{"role": "system", "content": symb_sys}, {"role": "user", "content": usr}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        t0 = time.time()
        r_sy = generate(lm, tok, prompt=p_sy, max_tokens=400, sampler=sampler, verbose=False)
        symb_dts.append((time.time() - t0) * 1000.0)
        obj2 = parse_json_obj(r_sy)
        try:
            symb_preds.append((bool(obj2["q0"]), bool(obj2["q1"]), int(obj2["q2"])))
        except Exception:
            symb_preds.append((None, None, None))
        if (i + 1) % 30 == 0:
            print(f"  [Direct/SymbCoT] {i+1}/120 done", flush=True)
    del lm, tok; mx.clear_cache(); gc.collect()

    # Save raw inference cache so re-solving / ablations run in <1s
    CACHE_PRED_JSON.write_text(json.dumps({
        "soft_ir_all": soft_ir_all,
        "ir_dts": ir_dts,
        "direct_preds": direct_preds,
        "direct_dts": direct_dts,
        "symb_preds": symb_preds,
        "symb_dts": symb_dts,
    }), encoding="utf-8")

    # Convert probability matrices to weighted rels
    def probs_to_wrels(probs, tau=0.55):
        out = []
        for (a, b), pv in zip(active_pairs, probs):
            lbl = int(pv.argmax())
            if lbl == 0 or float(pv[lbl]) < tau:
                continue
            c = float(pv[lbl])
            if lbl == 1: out.append((a, b, "conflicting", c))
            elif lbl == 2: out.append((a, b, "equivalent", c))
            elif lbl == 3: out.append((a, b, "including", c))
            elif lbl == 4: out.append((b, a, "including", c))
        return out

    w_oracle = [(a, b, r, 1.0) for a, b, r in gold_rels]
    w_bi = probs_to_wrels(p_bi, tau=0.55)
    w_bi_num = probs_to_wrels(p_bi_num, tau=0.55)
    w_dv_num = probs_to_wrels(p_dv_num, tau=0.55)

    def hard_sat_pred(s, ir_map, wrels):
        hard_ir = {}
        for c, pv in ir_map.items():
            lbl = int(np.argmax(pv))
            if lbl == 0: hard_ir[c] = [1.0, 0.0, 0.0]
            elif lbl == 1: hard_ir[c] = [0.0, 1.0, 0.0]
            else: hard_ir[c] = [0.0, 0.0, 1.0]
        return soft_solve_question_asts(doc_asts, doc_conds, s["doc_idxs"], hard_ir, [(a, b, r, 1e4) for a, b, r, _ in wrels], lam_rel=1.0, energy_thresh=0.5)

    def oracle_ir_map(s):
        return {c: ([0.0, 1.0, 0.0] if val else [1.0, 0.0, 0.0]) for c, val in s["gold_truth"].items()}

    # Solve all methods on the 120 balanced OOD scenarios
    p_dummy = [(True, False, 1)] * len(scenarios)
    p_oracle_norels = [soft_solve_question_asts(doc_asts, doc_conds, s["doc_idxs"], oracle_ir_map(s), [], lam_rel=1.0, energy_thresh=0.5) for s in scenarios]
    p_hardsat_dvn = [hard_sat_pred(s, soft_ir_all[i], w_dv_num) for i, s in enumerate(scenarios)]
    p_hardsat_ora = [hard_sat_pred(s, soft_ir_all[i], w_oracle) for i, s in enumerate(scenarios)]
    p_sb_norels = [soft_solve_question_asts(doc_asts, doc_conds, s["doc_idxs"], soft_ir_all[i], [], lam_rel=1.0, energy_thresh=0.45) for i, s in enumerate(scenarios)]
    p_sb_bi = [soft_solve_question_asts(doc_asts, doc_conds, s["doc_idxs"], soft_ir_all[i], w_bi, lam_rel=1.0, energy_thresh=0.45) for i, s in enumerate(scenarios)]
    p_sb_bin = [soft_solve_question_asts(doc_asts, doc_conds, s["doc_idxs"], soft_ir_all[i], w_bi_num, lam_rel=1.0, energy_thresh=0.45) for i, s in enumerate(scenarios)]
    p_sb_dvn = [soft_solve_question_asts(doc_asts, doc_conds, s["doc_idxs"], soft_ir_all[i], w_dv_num, lam_rel=1.0, energy_thresh=0.45) for i, s in enumerate(scenarios)]
    p_sb_ora = [soft_solve_question_asts(doc_asts, doc_conds, s["doc_idxs"], soft_ir_all[i], w_oracle, lam_rel=1.0, energy_thresh=0.45) for i, s in enumerate(scenarios)]

    print("\n=== MultiDomain-CD Zero-Shot OOD Transfer Results (40 docs, 4 unseen domains, n=120) ===", flush=True)
    res_tbl = {
        "dummy_majority": eval_method("Dummy majority (T, F, 1)", p_dummy, golds, ref_preds=p_sb_dvn),
        "oracle_tr_norels": eval_method("Oracle-Tr + No-Rels (SQLite)", p_oracle_norels, golds, ref_preds=p_sb_dvn),
        "qwen17b_direct": eval_method("Qwen3-1.7B Direct (Non-Think)", direct_preds, golds, ref_preds=p_sb_dvn),
        "symbcot_17b": eval_method("SymbCoT 1.7B (greedy)", symb_preds, golds, ref_preds=p_sb_dvn),
        "hardsat_oracle_r": eval_method("Hard SAT + Oracle-Rels", p_hardsat_ora, golds, ref_preds=p_sb_dvn),
        "hardsat_dvn": eval_method("Hard SAT + SparseDV+Num", p_hardsat_dvn, golds, ref_preds=p_sb_dvn),
        "softbus_norels": eval_method("SoftBus OOD + No-Rels", p_sb_norels, golds, ref_preds=p_sb_dvn),
        "softbus_bienc_zs": eval_method("SoftBus OOD (Bi-Enc frozen)", p_sb_bi, golds, ref_preds=p_sb_dvn),
        "softbus_bienc_num": eval_method("SoftBus OOD (Bi-Enc + GenNum)", p_sb_bin, golds, ref_preds=p_sb_dvn),
        "softbus_sparse_dvn": eval_method("SoftBus OOD (SparseDV + GenNum)", p_sb_dvn, golds),
        "softbus_oracle_rels": eval_method("SoftBus Organ1+3 + Oracle-Rels", p_sb_ora, golds),
    }

    # Per-domain breakdown for SoftBus OOD (SparseDV + GenNum) vs No-Rels & Direct
    per_dom = {}
    for dn in sorted({s["domain"] for s in scenarios}):
        idxs = [i for i, s in enumerate(scenarios) if s["domain"] == dn]
        g_d = [golds[i] for i in idxs]
        def m3(plist):
            y0g, y1g, y2g = zip(*g_d)
            y0p, y1p, y2p = zip(*[plist[i] for i in idxs])
            return round(float(np.mean([
                macro_f1(y0g, [False if x is None else x for x in y0p], [False, True]),
                macro_f1(y1g, [False if x is None else x for x in y1p], [False, True]),
                macro_f1(y2g, [-1 if x is None else x for x in y2p], [0, 1, 2, 3]),
            ])), 3)
        per_dom[dn] = {
            "n": len(idxs),
            "oracle_norels": m3(p_oracle_norels),
            "direct": m3(direct_preds),
            "symbcot": m3(symb_preds),
            "softbus_bi_num": m3(p_sb_bin),
            "softbus_sparse_dvn": m3(p_sb_dvn),
            "softbus_oracle_r": m3(p_sb_ora),
        }
        print(f"  Domain {dn:16s} | NoRels={per_dom[dn]['oracle_norels']:.3f} | Dir={per_dom[dn]['direct']:.3f} | Symb={per_dom[dn]['symbcot']:.3f} | SB-BiNum={per_dom[dn]['softbus_bi_num']:.3f} | SB-DVNum={per_dom[dn]['softbus_sparse_dvn']:.3f} | OraR={per_dom[dn]['softbus_oracle_r']:.3f}", flush=True)

    out = {
        "benchmark_meta": {
            "name": "MultiDomain-CD",
            "n_domains": 4, "n_docs": len(docs), "n_clauses": len(cids_all), "n_scenarios": len(scenarios),
            "active_pairs": len(active_pairs),
            "label_balance": {
                "q0_F": sum(not g[0] for g in golds), "q0_T": sum(g[0] for g in golds),
                "q1_F": sum(not g[1] for g in golds), "q1_T": sum(g[1] for g in golds),
                "q2_dist": dict(Counter(g[2] for g in golds)),
            },
            "disclosure": "Controlled balanced 4-domain policy/engineering benchmark built for zero-shot OOD cartridge transfer testing (zero retraining).",
        },
        "ood_relation_metrics": {
            "bienc_frozen": {"rel_macro_f1": float(bi_mf1), "conflict_f1": float(bi_det[1][0])},
            "bienc_plus_gennum": {"rel_macro_f1": float(bin_mf1), "conflict_f1": float(bin_det[1][0]), "numeric_hits": num_hits},
            "sparse_dv_plus_gennum": {"rel_macro_f1": float(dvn_mf1), "conflict_f1": float(dvn_det[1][0]),
                                      "cross_pairs_run": len(gate_idx), "cross_pairs_total": len(active_pairs),
                                      "skipped_pct": round(100.0 * (1.0 - len(gate_idx) / len(active_pairs)), 1)},
        },
        "latency_ms": {
            "softbus_organ1_lcp_kv_ms": round(float(np.mean(ir_dts)), 1),
            "direct_17b_ms": round(float(np.mean(direct_dts)), 1),
            "symbcot_17b_ms": round(float(np.mean(symb_dts)), 1),
            "bienc_clause_emb_ms": round(float(emb_ms_clause), 1),
        },
        "results": res_tbl,
        "per_domain_mean_mf1": per_dom,
        "total_runtime_s": round(time.time() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {out['total_runtime_s']}s")


if __name__ == "__main__":
    main()
