# Reproducibility Scripts (`repro/`)

These are the exact MLX research scripts used to run the main **SoftBus v3** experiments on Apple Silicon (`Apple M4 Pro, 64 GB unified memory`):

| Script | Purpose |
| :--- | :--- |
| `mdcr_eval_core.py` | MDCR AST builder, Kleene 3-valued evaluator, and exact hard SAT baseline |
| `exp_soft_energy_diag.py` | Exact branch-and-bound minimum-energy solver (`Organ 3`) |
| `exp_gate6a_nested_cv_q0.py` | Strict nested 4-fold doc-disjoint CV (`outer 5 docs, inner 3-fold on 15 docs`) |
| `exp_gate6b_v2_ynu.py` | Unified 3-organ `ConditionalQA` closure with exact token-LCP KV prefix cache (`Y/N/U`) |
| `exp_gate6c_baselines.py` | Same-supervision `LogReg`/`Bilinear NLI`, `SymbCoT`, `LoRA` baselines & offline compile cost |
| `export_cartridges.py` | Exports all 6 trained FP16 `.safetensors` cartridge heads + `manifest.json` |
| `build_demo_bundle.py` | Packs static `demo/data/demo_bundle.json` for zero-server Cloudflare/GitHub Pages hosting |

> **Note:** Training/re-running from scratch requires the external public datasets (`MDCR` and `ConditionalQA`) and local `Qwen3-Embedding-0.6B` / `Qwen3-1.7B` weights. To run the **released 6 FP16 cartridges immediately in pure PyTorch on any GPU/CPU or free Colab T4**, use the `softbus/` package and `notebooks/SoftBus_Colab_T4_Demo.ipynb` (zero MLX required).
