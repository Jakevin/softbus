"""Pure PyTorch implementations of all 6 SoftBus FP16 cartridge heads.

Zero MLX or Apple Silicon dependency. Directly loads the exported standard
FP16 `[out, in]` safetensors checkpoints via `safetensors.torch.load_file`.

Note exact LayerNorm vs GELU ordering (verified against MLX parity tests):
  - EnergyRelationHead, CrossEnergyHead, IsomorphicLogicOp, AtomicClauseHead:
      LayerNorm(GELU(Linear(x)))
  - CqaSharedHead:
      GELU(LayerNorm(Linear(x)))
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

REL_LABELS: List[str] = ["none", "conflicting", "equivalent", "including", "included"]
CQA_LABELS: List[str] = ["YES", "NO", "COND", "NA"]
INTACT_LABELS: List[str] = ["CONTRADICTS", "ENTAILS", "NEUTRAL"]


class EnergyRelationHead(nn.Module):
    """Bi-encoder compatibility head (mdcr_bienc_fp16.safetensors, 1.13 MB FP16).

    Inputs: L2-normalized embeddings (u, v) of shape (B, 1024).
    Outputs: 5-class logits [none, conflicting, equivalent, including, included].
    """

    def __init__(self, d: int = 1024, h: int = 256, drop: float = 0.25):
        super().__init__()
        self.proj = nn.Linear(d, h)
        self.ln = nn.LayerNorm(h)
        self.fc1 = nn.Linear(5 * h, h)
        self.fc2 = nn.Linear(h, 5)
        self.drop = nn.Dropout(drop)

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        zu = self.ln(F.gelu(self.proj(u)))
        zv = self.ln(F.gelu(self.proj(v)))
        feat = torch.cat([zu, zv, torch.abs(zu - zv), zu * zv, zu - zv], dim=-1)
        feat = self.drop(feat)
        hid = F.gelu(self.fc1(feat))
        hid = self.drop(hid)
        return self.fc2(hid)


class CrossEnergyHead(nn.Module):
    """Dual-view compatibility head (mdcr_dualview_fp16.safetensors, 1.69 MB FP16).

    Inputs: frozen Cross-1.7B hidden state h_cross (B, 2048) + optional L2-normed (u, v) (B, 1024).
    Outputs: 5-class logits [none, conflicting, equivalent, including, included].
    """

    def __init__(
        self,
        d_cross: int = 2048,
        d_emb: int = 1024,
        h: int = 256,
        use_bi: bool = True,
        drop: float = 0.35,
    ):
        super().__init__()
        self.use_bi = use_bi
        self.c_proj = nn.Linear(d_cross, h)
        self.c_ln = nn.LayerNorm(h)
        in_dim = h
        if use_bi:
            self.e_proj = nn.Linear(d_emb, 128)
            self.e_ln = nn.LayerNorm(128)
            in_dim += 5 * 128
        self.fc1 = nn.Linear(in_dim, h)
        self.fc2 = nn.Linear(h, 5)
        self.drop = nn.Dropout(drop)

    def forward(
        self,
        h_cross: torch.Tensor,
        u: Optional[torch.Tensor] = None,
        v: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        zc = self.c_ln(F.gelu(self.c_proj(h_cross)))
        if self.use_bi:
            assert u is not None and v is not None, "u and v required when use_bi=True"
            zu = self.e_ln(F.gelu(self.e_proj(u)))
            zv = self.e_ln(F.gelu(self.e_proj(v)))
            feat = torch.cat([zc, zu, zv, torch.abs(zu - zv), zu * zv, zu - zv], dim=-1)
        else:
            feat = zc
        feat = self.drop(feat)
        hid = F.gelu(self.fc1(feat))
        hid = self.drop(hid)
        return self.fc2(hid)


class IsomorphicLogicOp(nn.Module):
    """Shared-trunk 2-head operator (mdcr_intact_shared2h_fp16.safetensors, 1.63 MB FP16).

    0.6B-only dual-role operator mapping (x, y) -> [CONTRADICTS, ENTAILS, NEUTRAL].
    """

    def __init__(self, d: int = 1024, h: int = 256, two_head: bool = True, drop: float = 0.30):
        super().__init__()
        self.two_head = two_head
        self.proj_x = nn.Linear(d, h)
        self.proj_y = nn.Linear(d, h)
        self.ln = nn.LayerNorm(h)
        self.fc1 = nn.Linear(5 * h, h)
        self.drop = nn.Dropout(drop)
        self.head_shared = nn.Linear(h, 3)
        if two_head:
            self.head_goal = nn.Linear(h, 3)

    def encode_pair(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        zx = self.ln(F.gelu(self.proj_x(x)))
        zy = self.ln(F.gelu(self.proj_y(y)))
        feat = torch.cat([zx, zy, torch.abs(zx - zy), zx * zy, zx - zy], dim=-1)
        feat = self.drop(feat)
        hid = F.gelu(self.fc1(feat))
        hid = self.drop(hid)
        return hid

    def forward(self, x: torch.Tensor, y: torch.Tensor, role: str = "local") -> torch.Tensor:
        hid = self.encode_pair(x, y)
        if self.two_head and role == "goal":
            return self.head_goal(hid)
        return self.head_shared(hid)


class AtomicClauseHead(nn.Module):
    """Dual-head atomic clause verifier (cqa_atomic_clause_head_fp16.safetensors, 1.03 MB FP16).

    Inputs: L2-normalized query embedding q (B, 1024) and contextualized clause c (B, 1024).
    Outputs: (logit_evidence, logit_condition) each of shape (B,).
    """

    def __init__(self, d: int = 1024, h: int = 192, drop: float = 0.30):
        super().__init__()
        self.pq = nn.Linear(d, h)
        self.pc = nn.Linear(d, h)
        self.ln = nn.LayerNorm(h)
        self.fc1 = nn.Linear(4 * h, h)
        self.fc_ev = nn.Linear(h, 1)
        self.fc_co = nn.Linear(h, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, q: torch.Tensor, c: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zq = self.ln(F.gelu(self.pq(q)))
        zc = self.ln(F.gelu(self.pc(c)))
        feat = torch.cat([zq, zc, torch.abs(zq - zc), zq * zc], dim=-1)
        feat = self.drop(feat)
        hid = F.gelu(self.fc1(feat))
        hid = self.drop(hid)
        return self.fc_ev(hid).squeeze(-1), self.fc_co(hid).squeeze(-1)


class CqaSharedHead(nn.Module):
    """Shared-trunk 4-way ConditionalQA head (1.13–1.14 MB FP16).

    Note: MLX applies `gelu(ln(linear(x)))` in this module (distinct from the other 4 heads).
    """

    def __init__(
        self,
        d_cross: int = 2048,
        d_meta: int = 10,
        h: int = 256,
        use_meta: bool = True,
        drop: float = 0.35,
    ):
        super().__init__()
        self.use_meta = use_meta
        self.c_proj = nn.Linear(d_cross, h)
        self.c_ln = nn.LayerNorm(h)
        in_dim = h + d_meta if use_meta else h
        self.fc1 = nn.Linear(in_dim, h)
        self.ln1 = nn.LayerNorm(h)
        self.drop = nn.Dropout(drop)
        self.head_4way = nn.Linear(h, 4)
        self.head_cond = nn.Linear(h, 1)
        self.head_na = nn.Linear(h, 1)
        self.head_yn = nn.Linear(h, 1)

    def forward(
        self, h_cross: torch.Tensor, meta: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zc = F.gelu(self.c_ln(self.c_proj(h_cross)))
        if self.use_meta:
            assert meta is not None, "meta tensor required when use_meta=True"
            x = torch.cat([zc, meta], dim=-1)
        else:
            x = zc
        x = self.drop(x)
        t = F.gelu(self.ln1(self.fc1(x)))
        t = self.drop(t)
        return (
            self.head_4way(t),
            self.head_cond(t).squeeze(-1),
            self.head_na(t).squeeze(-1),
            self.head_yn(t).squeeze(-1),
        )


CARTRIDGE_SPECS: Dict[str, Tuple[str, type, dict]] = {
    "mdcr_bienc": ("mdcr_bienc_fp16.safetensors", EnergyRelationHead, {"d": 1024, "h": 256}),
    "mdcr_dualview": (
        "mdcr_dualview_fp16.safetensors",
        CrossEnergyHead,
        {"d_cross": 2048, "d_emb": 1024, "h": 256, "use_bi": True},
    ),
    "mdcr_intact_shared2h": (
        "mdcr_intact_shared2h_fp16.safetensors",
        IsomorphicLogicOp,
        {"d": 1024, "h": 256, "two_head": True},
    ),
    "cqa_atomic_clause_head": (
        "cqa_atomic_clause_head_fp16.safetensors",
        AtomicClauseHead,
        {"d": 1024, "h": 192},
    ),
    "cqa_shared_head_unwt": (
        "cqa_shared_head_unwt_fp16.safetensors",
        CqaSharedHead,
        {"d_cross": 2048, "d_meta": 10, "h": 256, "use_meta": True},
    ),
    "cqa_shared_head_nometa_bal": (
        "cqa_shared_head_nometa_bal_fp16.safetensors",
        CqaSharedHead,
        {"d_cross": 2048, "d_meta": 10, "h": 256, "use_meta": False},
    ),
}


def load_cartridge(
    name: str,
    cartridges_dir: str | Path | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> nn.Module:
    """Load a SoftBus FP16 safetensors cartridge directly into PyTorch (eval mode)."""
    if name not in CARTRIDGE_SPECS:
        raise KeyError(f"Unknown cartridge '{name}'. Valid: {sorted(CARTRIDGE_SPECS)}")
    filename, cls, kwargs = CARTRIDGE_SPECS[name]
    base = Path(cartridges_dir) if cartridges_dir else Path(__file__).resolve().parent.parent / "cartridges"
    path = base / filename
    model = cls(**kwargs)
    state = load_file(str(path), device="cpu")
    model.load_state_dict(state, strict=True)
    model.to(device=device, dtype=dtype)
    model.eval()
    return model


def load_manifest(cartridges_dir: str | Path | None = None) -> dict:
    base = Path(cartridges_dir) if cartridges_dir else Path(__file__).resolve().parent.parent / "cartridges"
    return json.loads((base / "manifest.json").read_text(encoding="utf-8"))


@torch.no_grad()
def predict_bienc_sym(model: EnergyRelationHead, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Directionally symmetric 5-class probabilities via swapped averaging."""
    p_ab = F.softmax(model(u, v), dim=-1)
    p_ba = F.softmax(model(v, u), dim=-1)
    inv = torch.tensor([0, 1, 2, 4, 3], device=p_ba.device)
    return 0.5 * (p_ab + p_ba.index_select(-1, inv))


# ---------------------------------------------------------------------------
# Deterministic numeric threshold comparators (Organ 3 arithmetic guard)
# ---------------------------------------------------------------------------

def extract_gpa_threshold(text: str) -> Optional[float]:
    low = text.lower()
    if "gpa" not in low and "grade point average" not in low:
        return None
    m = re.search(r"(\d\.\d{1,2})\s*(?:out of|on a|/|\s*gpa|\s*or|\s*minimum|\s*average|\s*\.|,|$)", low)
    if not m:
        m = re.search(r"(?:gpa|average|minimum|least)\D{0,18}(\d\.\d{1,2})", low)
    if m:
        val = float(m.group(1))
        if 1.0 <= val <= 4.0:
            return val
    return None


def numeric_override_label(text_a: str, text_b: str) -> Optional[int]:
    """MDCR lower-bound GPA comparator returning 5-class label id or None.

    Returns:
      2 = equivalent, 4 = included (A stricter -> A => B), 3 = including (B stricter -> B => A).
    """
    ga = extract_gpa_threshold(text_a)
    gb = extract_gpa_threshold(text_b)
    if ga is None or gb is None:
        return None
    la, lb = text_a.lower(), text_b.lower()
    pos_kw = ("not less than", "at least", "minimum", "or higher", "or above", "maintain")
    if not (any(w in la for w in pos_kw) and any(w in lb for w in pos_kw)):
        return None
    if abs(ga - gb) < 1e-6:
        return 2
    if ga > gb:
        return 4
    return 3


_SPEC_NUM_RE = re.compile(
    r"(?P<op><=|>=|<|>|at most|at least|no more than|no less than|under|below|over|above|exceed(?:s|ing)?|max(?:imum)?|min(?:imum)?|up to)?\s*"
    r"(?P<val>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>ms|msec|s|sec|seconds?|gb|mb|tb|kb|w|watts?|mw|%|gpa|ghz|mhz)\b",
    re.IGNORECASE,
)
_UNIT_NORM = {
    "ms": ("time", 1.0),
    "msec": ("time", 1.0),
    "s": ("time", 1000.0),
    "sec": ("time", 1000.0),
    "second": ("time", 1000.0),
    "seconds": ("time", 1000.0),
    "kb": ("mem", 1.0 / 1024.0),
    "mb": ("mem", 1.0),
    "gb": ("mem", 1024.0),
    "tb": ("mem", 1024.0 * 1024.0),
    "mw": ("power", 0.001),
    "w": ("power", 1.0),
    "watt": ("power", 1.0),
    "watts": ("power", 1.0),
    "%": ("pct", 1.0),
    "gpa": ("gpa", 1.0),
    "mhz": ("freq", 1.0),
    "ghz": ("freq", 1000.0),
}
_UPPER_OPS = {"<=", "<", "at most", "no more than", "under", "below", "max", "maximum", "up to"}
_LOWER_OPS = {">=", ">", "at least", "no less than", "over", "above", "exceed", "exceeds", "exceeding", "min", "minimum"}
_DATE_RE = re.compile(r"\b(20\d{2}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01]))\b")


def extract_spec_thresholds(text: str) -> List[Tuple[str, str, float, str]]:
    """Extract normalized (dimension, bound_dir, value_norm, raw_match) from engineering/policy prose."""
    out: List[Tuple[str, str, float, str]] = []
    for m in _SPEC_NUM_RE.finditer(text):
        unit = m.group("unit").lower()
        if unit not in _UNIT_NORM:
            continue
        dim, mult = _UNIT_NORM[unit]
        op = (m.group("op") or "").strip().lower()
        if op in _UPPER_OPS:
            bdir = "le"
        elif op in _LOWER_OPS:
            bdir = "ge"
        else:
            bdir = "eq"
        out.append((dim, bdir, float(m.group("val")) * mult, m.group(0).strip()))
    for m in _DATE_RE.finditer(text):
        raw = m.group(1).replace("/", "-")
        parts = [int(p) for p in raw.split("-")]
        ord_val = parts[0] * 10000 + parts[1] * 100 + parts[2]
        out.append(("date", "eq", float(ord_val), raw))
    return out


def spec_numeric_compare(text_a: str, text_b: str) -> Optional[str]:
    """Compare two clauses sharing a numeric dimension (time/mem/power/pct/gpa/freq/date)."""
    ta = extract_spec_thresholds(text_a)
    tb = extract_spec_thresholds(text_b)
    if not ta or not tb:
        return None
    findings: List[str] = []
    for da, ba, va, ra in ta:
        for db, bb, vb, rb in tb:
            if da != db:
                continue
            if abs(va - vb) < 1e-6 and ba == bb:
                continue
            if ba == "le" and bb == "ge" and va < vb:
                findings.append(f"CONFLICT ({da}): '{ra}' vs '{rb}'")
            elif ba == "ge" and bb == "le" and va > vb:
                findings.append(f"CONFLICT ({da}): '{ra}' vs '{rb}'")
            elif ba == "eq" and bb == "eq" and abs(va - vb) > 1e-6:
                findings.append(f"MISMATCH ({da}): '{ra}' vs '{rb}'")
            elif ba == "le" and bb == "le" and abs(va - vb) > 1e-6:
                stricter = ra if va < vb else rb
                findings.append(f"STRICTNESS ({da}): '{stricter}' is tighter than '{rb if va < vb else ra}'")
            elif ba == "ge" and bb == "ge" and abs(va - vb) > 1e-6:
                stricter = ra if va > vb else rb
                findings.append(f"STRICTNESS ({da}): '{stricter}' is tighter than '{rb if va > vb else ra}'")
    return "; ".join(findings) if findings else None
