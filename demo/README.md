# SoftBus Interactive Static Demo

Zero-server, client-side interactive artifact for:

> **SoftBus: Decoupling Semantic Translation, Pluggable Compatibility Cartridges, and Soft-Energy Verification for Multi-Document Conditional Reasoning**
> HsuChen Lo, Chen-Yang Cheng (National Taipei University of Technology, Taipei, Taiwan)

## What It Includes

1. **Tab 1 — MDCR Pluggable Cartridge Lab**: Hot-swap any of the 20 real crawled scholarship cartridges, inject single-clause `T ↔ F` translator flips, tune `λ_r` and `τ_E`, switch relation sources (`Ens 3-Way + Num Tool OOF`, `Oracle`, `None`), inspect exact branch-and-bound subset energies `E*(S)` in JS (`solver.js`, verified for 20/20 parity against Python `soft_solve_question`), compare against real `27B-8bit Think`, and explore all 10 real Gate 4A prose-mutation edits.
2. **Tab 2 — ConditionalQA Unseen-URL Verifier**: 24 real unseen-URL dev items across `YES`, `NO`, `COND`, and `NA` (with an `n=153` anti-shortcut filter), interactive `Raw` vs. `Contextualized` Plane-A toggle, Top-10 clause `P(is_evidence)` / `P(is_condition)` scores, and `CQA-Shared (1.13 MB, 286 ms)` vs. `Qwen3-1.7B Direct Full (989 ms)` comparison.
3. **Tab 3 — Benchmarks, INTACT Sharing Control & Cartridge Artifacts**: Interactive SVG Pareto frontier (`n=60` and `n=10`), Gate 5 INTACT 7-variant matched-parameter sharing control (`0.6B`-only, 84 runs), full `MDCR n=517` table, exported `.safetensors` cartridge manifest (`cartridges/manifest.json`), and honest limitations cards.

## Local Preview

```bash
cd /Volumes/1Tb/projects/durit-cartridge-verifier/demo
python3 -m http.server 8765
# Open http://localhost:8765
```

## Static Deployment (Permanent Reviewer URL)

### Cloudflare Pages
```bash
cd /Volumes/1Tb/projects/durit-cartridge-verifier/demo
npx wrangler pages deploy . --project-name softbus-demo
```

### GitHub Pages
Copy the contents of `demo/` into a `docs/` folder (or `gh-pages` branch) and enable GitHub Pages in repository settings. No build step is required.

## Files

- `index.html` — Single-page layout (3 tabs)
- `styles.css` — Okabe-Ito colorblind-safe editorial theme
- `solver.js` — Exact JS port of SoftBus Soft-Energy branch-and-bound, Hard SAT propagator, and GPA numeric comparator
- `app.js` — Interactive UI rendering, SVG relation graph, Pareto & INTACT charts
- `data/demo_bundle.json` — Real frozen evaluation slices (reproducible via `../scripts/build_demo_bundle.py`)
