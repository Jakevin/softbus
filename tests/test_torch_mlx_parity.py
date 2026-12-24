"""Verify exact numerical parity between original MLX cartridge heads and pure-PyTorch mirrors.

Usage:
  1. Dump MLX reference outputs:
     <mlx-python> tests/test_torch_mlx_parity.py --mode dump-mlx --out /tmp/softbus_mlx_ref.npz
  2. Compare pure PyTorch outputs:
     <torch-python> tests/test_torch_mlx_parity.py --mode compare-torch --ref /tmp/softbus_mlx_ref.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REL_ROOT = Path(__file__).resolve().parent.parent
ORIG_SCRIPTS = Path("/Volumes/1Tb/projects/durit-cartridge-verifier/scripts")
CARTRIDGES_DIR = REL_ROOT / "cartridges"


def make_inputs(seed: int = 2026, batch: int = 16) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def unit(n, d):
        x = rng.standard_normal((n, d)).astype(np.float32)
        return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)

    return {
        "u": unit(batch, 1024),
        "v": unit(batch, 1024),
        "h_cross": unit(batch, 2048),
        "meta": rng.standard_normal((batch, 10)).astype(np.float32),
    }


def dump_mlx(out_path: Path) -> None:
    import mlx.core as mx

    sys.path.insert(0, str(ORIG_SCRIPTS))
    from exp_gate1_plane_b_cross_ft import CrossEnergyHead as MlxCross
    from exp_gate3a_cqa_atomic import AtomicClauseHead as MlxAtomic
    from exp_gate4c_cqa_upgrade import CqaSharedHead as MlxCqaShared
    from exp_gate5_intact_shared import IsomorphicLogicOp as MlxIntact
    from exp_plane_b_verifier import EnergyRelationHead as MlxBiEnc

    inp = make_inputs()
    u = mx.array(inp["u"])
    v = mx.array(inp["v"])
    hc = mx.array(inp["h_cross"])
    meta = mx.array(inp["meta"])

    def load_into(mod, fname):
        weights = mx.load(str(CARTRIDGES_DIR / fname))
        mod.load_weights(list(weights.items()))
        # Promote to float32 for clean cross-framework comparison
        mod.set_dtype(mx.float32)
        return mod

    results = {}

    m_bi = load_into(MlxBiEnc(d=1024, h=256), "mdcr_bienc_fp16.safetensors")
    y_bi = m_bi(u, v, training=False)
    mx.eval(y_bi)
    results["mdcr_bienc"] = np.array(y_bi, dtype=np.float32)

    m_dv = load_into(MlxCross(d_cross=2048, d_emb=1024, h=256, use_bi=True), "mdcr_dualview_fp16.safetensors")
    y_dv = m_dv(hc, u, v, training=False)
    mx.eval(y_dv)
    results["mdcr_dualview"] = np.array(y_dv, dtype=np.float32)

    m_in = load_into(MlxIntact(d=1024, h=256, two_head=True), "mdcr_intact_shared2h_fp16.safetensors")
    y_in_loc = m_in(u, v, role="local", stop_grad_goal=False, training=False)
    y_in_goal = m_in(u, v, role="goal", stop_grad_goal=False, training=False)
    mx.eval(y_in_loc, y_in_goal)
    results["mdcr_intact_shared2h_local"] = np.array(y_in_loc, dtype=np.float32)
    results["mdcr_intact_shared2h_goal"] = np.array(y_in_goal, dtype=np.float32)

    m_at = load_into(MlxAtomic(d=1024, h=192), "cqa_atomic_clause_head_fp16.safetensors")
    y_ev, y_co = m_at(u, v, training=False)
    mx.eval(y_ev, y_co)
    results["cqa_atomic_clause_head_ev"] = np.array(y_ev, dtype=np.float32)
    results["cqa_atomic_clause_head_co"] = np.array(y_co, dtype=np.float32)

    m_cu = load_into(MlxCqaShared(d_cross=2048, d_meta=10, h=256, use_meta=True), "cqa_shared_head_unwt_fp16.safetensors")
    cu_4, cu_c, cu_n, cu_y = m_cu(hc, meta, training=False)
    mx.eval(cu_4, cu_c, cu_n, cu_y)
    results["cqa_shared_head_unwt_4way"] = np.array(cu_4, dtype=np.float32)
    results["cqa_shared_head_unwt_cond"] = np.array(cu_c, dtype=np.float32)
    results["cqa_shared_head_unwt_na"] = np.array(cu_n, dtype=np.float32)
    results["cqa_shared_head_unwt_yn"] = np.array(cu_y, dtype=np.float32)

    m_cn = load_into(
        MlxCqaShared(d_cross=2048, d_meta=10, h=256, use_meta=False), "cqa_shared_head_nometa_bal_fp16.safetensors"
    )
    cn_4, cn_c, cn_n, cn_y = m_cn(hc, None, training=False)
    mx.eval(cn_4, cn_c, cn_n, cn_y)
    results["cqa_shared_head_nometa_bal_4way"] = np.array(cn_4, dtype=np.float32)
    results["cqa_shared_head_nometa_bal_cond"] = np.array(cn_c, dtype=np.float32)
    results["cqa_shared_head_nometa_bal_na"] = np.array(cn_n, dtype=np.float32)
    results["cqa_shared_head_nometa_bal_yn"] = np.array(cn_y, dtype=np.float32)

    np.savez(out_path, **results)
    print(f"Dumped {len(results)} MLX reference tensors to {out_path}")


def compare_torch(ref_path: Path, tol: float = 5e-3) -> None:
    import torch

    sys.path.insert(0, str(REL_ROOT))
    from softbus.torch_cartridges import load_cartridge

    ref = np.load(ref_path)
    inp = make_inputs()
    u = torch.from_numpy(inp["u"])
    v = torch.from_numpy(inp["v"])
    hc = torch.from_numpy(inp["h_cross"])
    meta = torch.from_numpy(inp["meta"])

    pt_out = {}
    with torch.no_grad():
        pt_out["mdcr_bienc"] = load_cartridge("mdcr_bienc", CARTRIDGES_DIR)(u, v).numpy()
        pt_out["mdcr_dualview"] = load_cartridge("mdcr_dualview", CARTRIDGES_DIR)(hc, u, v).numpy()

        m_in = load_cartridge("mdcr_intact_shared2h", CARTRIDGES_DIR)
        pt_out["mdcr_intact_shared2h_local"] = m_in(u, v, role="local").numpy()
        pt_out["mdcr_intact_shared2h_goal"] = m_in(u, v, role="goal").numpy()

        y_ev, y_co = load_cartridge("cqa_atomic_clause_head", CARTRIDGES_DIR)(u, v)
        pt_out["cqa_atomic_clause_head_ev"] = y_ev.numpy()
        pt_out["cqa_atomic_clause_head_co"] = y_co.numpy()

        cu_4, cu_c, cu_n, cu_y = load_cartridge("cqa_shared_head_unwt", CARTRIDGES_DIR)(hc, meta)
        pt_out["cqa_shared_head_unwt_4way"] = cu_4.numpy()
        pt_out["cqa_shared_head_unwt_cond"] = cu_c.numpy()
        pt_out["cqa_shared_head_unwt_na"] = cu_n.numpy()
        pt_out["cqa_shared_head_unwt_yn"] = cu_y.numpy()

        cn_4, cn_c, cn_n, cn_y = load_cartridge("cqa_shared_head_nometa_bal", CARTRIDGES_DIR)(hc, None)
        pt_out["cqa_shared_head_nometa_bal_4way"] = cn_4.numpy()
        pt_out["cqa_shared_head_nometa_bal_cond"] = cn_c.numpy()
        pt_out["cqa_shared_head_nometa_bal_na"] = cn_n.numpy()
        pt_out["cqa_shared_head_nometa_bal_yn"] = cn_y.numpy()

    all_ok = True
    print("=== MLX <-> PyTorch Parity (FP16 safetensors loaded in FP32) ===")
    for k in sorted(pt_out):
        diff = float(np.max(np.abs(pt_out[k] - ref[k])))
        mean_diff = float(np.mean(np.abs(pt_out[k] - ref[k])))
        ok = diff < tol
        all_ok = all_ok and ok
        print(f"  {k:34s} | max_abs={diff:.2e} | mean_abs={mean_diff:.2e} | {'PASS' if ok else 'FAIL'}")

    # Also verify exact argmax agreement on classification heads
    for k in ["mdcr_bienc", "mdcr_dualview", "mdcr_intact_shared2h_local", "mdcr_intact_shared2h_goal",
              "cqa_shared_head_unwt_4way", "cqa_shared_head_nometa_bal_4way"]:
        eq = int((pt_out[k].argmax(axis=-1) == ref[k].argmax(axis=-1)).sum())
        tot = int(ref[k].shape[0])
        print(f"  argmax {k:27s} | {eq}/{tot} exact")
        if eq != tot:
            all_ok = False

    if not all_ok:
        raise SystemExit(1)
    print("PARITY_ALL_PASS")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dump-mlx", "compare-torch"], required=True)
    ap.add_argument("--out", type=Path, default=Path("/tmp/softbus_mlx_ref.npz"))
    ap.add_argument("--ref", type=Path, default=Path("/tmp/softbus_mlx_ref.npz"))
    ap.add_argument("--tol", type=float, default=5e-3)
    args = ap.parse_args()
    if args.mode == "dump-mlx":
        dump_mlx(args.out)
    else:
        compare_torch(args.ref, tol=args.tol)


if __name__ == "__main__":
    main()
