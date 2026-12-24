# SoftBus

**Decoupling Semantic Translation, Pluggable Compatibility Cartridges, and Soft-Energy Verification for Multi-Document Conditional Reasoning**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25587755.svg)](https://doi.org/10.5281/zenodo.25587755)
[![Live Static Demo](https://img.shields.io/badge/Live%20Demo-Cloudflare%20Pages-0072B2)](https://softbus-demo.pages.dev/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jakevin/softbus/blob/main/notebooks/SoftBus_Colab_T4_Demo.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-009E73.svg)](LICENSE)

> **HsuChen Lo\***, **Chen-Yang Cheng†**  
> Department of Industrial Engineering and Management, National Taipei University of Technology, Taipei, Taiwan  
> *Corresponding author: `cycheng@ntut.edu.tw`*

![SoftBus Graphical Abstract](paper/GraphicalAbstract.png)

## Quick Access

- **Zero-Server Live Demo (English default, `?lang=zh` Traditional Chinese):** https://softbus-demo.pages.dev/
- **Free Google Colab T4 Notebook (upload `.md`/`.txt`/`.pdf` specs & live MDCR hot-swap):** [notebooks/SoftBus_Colab_T4_Demo.ipynb](https://colab.research.google.com/github/Jakevin/softbus/blob/main/notebooks/SoftBus_Colab_T4_Demo.ipynb)
- **Zenodo Preprint (DOI):** [https://doi.org/10.5281/zenodo.25587755](https://doi.org/10.5281/zenodo.25587755) ([`SoftBus_v4_preprint.pdf`](paper/SoftBus_v4_preprint.pdf) · Concept DOI: `10.5281/zenodo.25587754`)
- **Open-Source Balanced 4-Domain OOD Benchmark (`MultiDomain-CD`, 40 docs, 120 scenarios):** [`data/multidomain_cd.json`](data/multidomain_cd.json)
- **All 6 Exported FP16 Cartridges (`7.76 MB` total, standard `.safetensors`):** [`cartridges/`](cartridges/manifest.json)

## Highlights

- **Soft-IR over binary logic:** Replaces brittle binary commitments (`Logic-LM` style hard SAT drops `q0` from `70.0% → 38.3%` with oracle relations) with calibrated three-way logits and an exact branch-and-bound minimum-energy core (`+23.4 pp` `q0` rescue on real `Qwen3-1.7B` probabilities).
- **Strict nested 4-fold doc-disjoint CV (`MDCR n=517`):** Lifts `q1` exact match from `39.7%` (oracle-parsed no-relations) to **`89.2%`** and `q2` Macro-F1 to **`0.500`** (`q0` on `n=60` rises from `0.434 → 0.607`), while running at **`962 ms`** online via exact token-LCP KV caching (**`13.8×`** faster than `Qwen3.8-27B-8bit Direct` on `n=60`, **`17.0×`** faster than `1.7B Think`).
- **Beats same-supervision & parameter/view-matched rivals:** Outperforms same-fold `LogReg 0.6B`, `Bilinear NLI 0.6B`, `LogReg Cross-1.7B`, `LogReg DualView`, and parameter-matched MLPs (`MLP-0.6B` `0.394`, exact dual-view `Concat-MLP` `0.406` vs. `Ens3Way+Num` **`0.476`**; `p ≤ 0.0314` on `q2`), plus `SymbCoT` (`p ≤ 1.8e-4` on `q1/q2`) and `LoRA 1.7B` (`n=60`).
- **Sparse `Bi-Enc` gating & scaling:** On real `MDCR`, gating `Cross-1.7B` at `τ_pre = 0.40` skips **`72.5%`** of calls with zero `q1`/`q2` accuracy loss (`148.2×` faster offline compile at `N = 500` docs); exact branch-and-bound (`Organ 3`) stays under `13 ms` median up to `m = 6` active docs (`0/30` timeouts, `155.4 ms` at `m = 8`).
- **Balanced 4-domain zero-shot OOD (`MultiDomain-CD`, 40 docs, `n=120`):** Frozen `MDCR` cartridges + generic numeric comparator lift mean Macro-F1 from `0.464` (`Direct`) and `0.342` (`SymbCoT`) to **`0.627`** (`SparseDV+Num`: `0.624`, skipping `87.3%` of `Cross-1.7B` calls), while candidly isolating OOD semantic-head shift (`Bi-Enc` alone `Rel M-F1 = 0.199 → 0.483` with numeric comparator).
- **0.6B-only isomorphic sharing:** A `1.63 MB` shared-trunk two-head operator reaches `93.0%` `q1` accuracy with zero `1.7B` calls at query time.
- **Unseen-URL `ConditionalQA` (59 disjoint URLs):** `CQA-Shared (1.13 MB, 306 ms end-to-end / 286 ms readout, 3.2× faster than Direct)` improves four-way Macro-F1 from `0.382` (zero-shot Direct) and `0.284` (same-supervision LoRA) to **`0.486`** (`+0.202 F1`, `p = 0.040`, `25×` smaller and `2.3×` faster than LoRA).

## Pure-PyTorch Quick Start (Zero MLX Required)

All 6 checkpoints are standard FP16 `[out, in]` `.safetensors` files loadable directly with `safetensors.torch.load_file`:

```bash
pip install -r requirements.txt
```

```python
import torch
from softbus import load_cartridge, predict_bienc_sym, numeric_override_label, chunk_document

bienc = load_cartridge("mdcr_bienc", "cartridges/")  # 1.13 MB FP16, pure PyTorch
u = torch.nn.functional.normalize(torch.randn(4, 1024), dim=-1)
v = torch.nn.functional.normalize(torch.randn(4, 1024), dim=-1)
probs = predict_bienc_sym(bienc, u, v)  # [none, conflicting, equivalent, including, included]

print(numeric_override_label("Minimum GPA of 3.8", "At least 3.0 GPA"))  # 4 -> included (A => B)
clauses = chunk_document("# Spec\n## Latency\n- Latency must be at most 250 ms.")
```

## MLX ↔ PyTorch Numerical Parity

Verified via `tests/test_torch_mlx_parity.py` on deterministic unit-norm batches (`B=16`, promoted to FP32). Every classification head achieves **16/16 exact argmax agreement**:

| Cartridge Checkpoint | Size (MB) | Output Tensor(s) | Max Abs Diff | Mean Abs Diff |
| :--- | ---: | :--- | :---: | :---: |
| `mdcr_bienc_fp16.safetensors` | 1.13 | 5-way logits | `6.10e-05` | `1.14e-05` |
| `mdcr_dualview_fp16.safetensors` | 1.69 | 5-way logits | `1.14e-05` | `3.41e-06` |
| `mdcr_intact_shared2h_fp16.safetensors` | 1.63 | local / goal (3-way) | `2.29e-05` / `2.67e-05` | `4.09e-06` / `4.05e-06` |
| `cqa_atomic_clause_head_fp16.safetensors` | 1.03 | ev / cond logits | `1.67e-06` / `7.15e-06` | `7.77e-07` / `2.00e-06` |
| `cqa_shared_head_unwt_fp16.safetensors` | 1.14 | 4-way / aux heads | `2.38e-06` | `3.58e-07` |
| `cqa_shared_head_nometa_bal_fp16.safetensors` | 1.13 | 4-way / aux heads | `1.91e-06` | `3.88e-07` |

## Repository Structure

```text
softbus/
├── softbus/                  # Pure-PyTorch package (cartridges, energy solver, chunker)
├── cartridges/               # All 6 exported FP16 .safetensors heads (7.76 MB) + manifest.json
├── notebooks/                # Free Colab T4 3-cell Gradio demo (.md/.txt/.pdf + MDCR hot-swap)
├── tests/                    # MLX <-> PyTorch numerical parity test
├── demo/                     # Zero-server static web app deployed to Cloudflare Pages
├── repro/                    # Original MLX evaluation scripts (Nested CV, Gate 6A–6C)
├── data/                     # Balanced 4-domain MultiDomain-CD OOD benchmark (40 docs, 120 scenarios)
└── paper/                    # SoftBus_v4_preprint.pdf, GraphicalAbstract.png, Highlights.txt, exact_stats.json
```

## Honest Scope & Limitations

- The exported `1.03–1.69 MB` heads were trained on **MDCR** (20 single-domain scholarship documents) and **ConditionalQA** (UK government policies). In the Colab T4 notebook's arbitrary spec/PDF mode, they serve as **fast pre-screening and routing assistants** paired with deterministic numeric comparisons and `Qwen3-1.7B` interactive clarification — not certified formal verifiers.
- Offline `Cross-1.7B` hidden-state extraction costs `83.62 ms`/directed pair (`702.4 s` once for 20 MDCR docs; `123.4 s` for one new 6-clause doc); `Bi-Enc 0.6B` only re-encodes at `15.2 ms`/clause.
- On `ConditionalQA`, independent per-clause `Y/N/U` scoring raises `COND` recall (`0.588` / `0.647` fused) but trails joint cross-attention on interacting-exception `NO` decisions (`0.14` vs. `0.50`).

## Citation

```bibtex
@misc{lo2026softbus,
  title={SoftBus: Decoupling Semantic Translation, Pluggable Compatibility Cartridges, and Soft-Energy Verification for Multi-Document Conditional Reasoning},
  author={Lo, HsuChen and Cheng, Chen-Yang},
  publisher={Zenodo},
  doi={10.5281/zenodo.25587755},
  url={https://doi.org/10.5281/zenodo.25587755},
  year={2026}
}
```
