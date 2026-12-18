# BAQR & Hard-Negative Supervision — PV-EL Inspection Reproducibility

Code, auxiliary losses, reference tables, and verification tools accompanying the manuscript *False-alarm suppression and defect-sensitivity trade-offs in electroluminescence inspection of crystalline-silicon photovoltaic cells* (Nouamane Ayadi, Yassine Chaibi, Badr Elkari, Mohamed Benslimane; target journal: *Solar Energy Materials and Solar Cells*).

The repository provides the BAQR and top-50 negative-query BCE losses, offline fixed-operating-point evaluation and paired-contrast tools across all **9** Co-DINO models, and SHA-256 verification scripts for the archived model weights on Zenodo:

- **Zenodo v2.0.0 DOI (all 9 checkpoints):** [10.5281/zenodo.25399019](https://doi.org/10.5281/zenodo.25399019)
- **Zenodo Concept DOI (cite all versions):** [10.5281/zenodo.24160246](https://doi.org/10.5281/zenodo.24160246)
- **Previous v1 release DOI:** [10.5281/zenodo.24160247](https://doi.org/10.5281/zenodo.24160247)

## Experimental design

All 9 models fine-tune the same COCO-pretrained 5-scale ViT-L Co-DINO architecture (12 defect classes, 1,500 matching queries, seed 4) on a shared PVEL-AD annotated split (`715` defective training images / `1,496` objects; `175` validation images / `390` objects) and are partitioned into three bounded groups:

1. **Anchor (`baseline`):** 1-stage 30-epoch defect-only training (`0` healthy cells).
2. **Experiment 1 (matched 100-healthy-cell loss study):** `clean_control` (native multi-layer QFL only), `plain_baqr` (margin hinge `m = 0.05`, `lambda = 0.10`, top `K = 50`), `entropy_baqr*` (entropy-gated hinge, secondary parity-flagged), and `bce_top50` (top-50 winner-class negative BCE, `lambda = 0.10`), all trained on the exact same `715` defective + `100` randomly sampled healthy cells for 30 epochs.
3. **Experiment 2 (two-stage 300-mined-healthy-cell HNM):** `generic_hnm` (confidence-only ranking), `el_hnm` (ridge/grid/texture EL weighting), `el_hnm_baqr*` (`el_hnm` + Plain BAQR in Stage 2, secondary parity-flagged), and `reduced_el_hnm` (texture-only weighting), each running an identical 10-epoch Stage-1 warmup, mining the top-`300` hardest cells from the `900`-cell healthy pool, and fine-tuning for 20 Stage-2 epochs.

Detailed loss equations, analytical gradient derivations (`18x–975x` native final-layer QFL dominance over Plain BAQR across `p in [0.25, 0.90]`), and Stage-1 nondeterminism diagnostics (`21.7%` mined-pool churn across code-identical EL-HNM warmups) are summarized in [docs/METHOD.md](docs/METHOD.md).

## Held-out results (`s = 0.25`)

All 9 checkpoints are evaluated on frozen held-out PVEL-AD cohorts of **500 unseen healthy cells** and **2,000 defective cells** (`3,550` annotations: `2,320` fingers [65.4%], `279` cracks, and 7 additional categories). Fixed-operating-point metrics use confidence `>= 0.25`, classwise hard NMS at IoU `0.50`, and confidence-ordered class-aware greedy matching at IoU `>= 0.50`.

| Group | Model | Good alarms / 500 | Good boxes (`B_good`) | Matched TP / 3,550 | Defect FP | Matched cracks / 279 | COCO AP | AP50 | AP75 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Anchor | `baseline` | 282 (56.4%) | 450 | 3,273 | 1,468 | 228 | 0.606 | 0.863 | 0.658 |
| Exp. 1 | `clean_control` | 130 (26.0%) | 197 | 3,312 | 1,978 | 241 | 0.569 | 0.825 | 0.619 |
| Exp. 1 | `plain_baqr` | 103 (20.6%) | 144 | 3,300 | 1,622 | 235 | 0.576 | 0.834 | 0.621 |
| Exp. 1 | `entropy_baqr`* | 83 (16.6%) | 99 | 3,288 | 1,372 | 225 | 0.566 | 0.829 | 0.601 |
| Exp. 1 | `bce_top50` | 70 (14.0%) | 84 | 3,221 | 1,040 | 211 | 0.558 | 0.833 | 0.573 |
| Exp. 2 | `generic_hnm` | 9 (1.8%) | 9 | 3,123 | 828 | 175 | 0.560 | 0.805 | 0.625 |
| Exp. 2 | `el_hnm` | 7 (1.4%) | 9 | 3,120 | 999 | 177 | 0.566 | 0.832 | 0.616 |
| Exp. 2 | `el_hnm_baqr`* | 12 (2.4%) | 16 | 3,166 | 920 | 159 | 0.579 | 0.828 | 0.613 |
| Exp. 2 | `reduced_el_hnm` | 10 (2.0%) | 13 | 3,166 | 1,089 | 181 | 0.579 | 0.827 | 0.626 |

\\*Unresolved validation-parity discrepancies beyond the `0.003` tolerance (`entropy_baqr`: `0.672/0.899` vs. archived `0.665/0.885`; `el_hnm_baqr`: AP75 delta `0.004`); treated as secondary diagnostics and excluded from confirmatory claims.

### Key verified findings

- **AP–alarm dissociation:** Across all 9 models, healthy-cell alarms drop by **55.0 percentage points** (`56.4%` in `baseline` to `1.4%` in `el_hnm`), while held-out COCO AP spans just **0.048** (`0.558`–`0.606`).
- **Linear-defect asymmetry:** `93.8%`–`97.6%` of non-HNM healthy-cell false boxes (`94.9%`, `94/99`, in `entropy_baqr*`) fall in linear classes (`crack`, `finger`, `thick_line`). Macroscopic areal classes remain `93.3%`–`100.0%` invariant (including `black_core` max `98.3%`), whereas HNM `thick_line` recall drops to `74.9%`–`82.6%` and `crack` recall drops from `86.38%` to `56.99%`–`64.87%` via complete background suppression (`IoU < 0.10`).
- **Precommitted pairwise contrasts:**
  - `plain_baqr` vs. `clean_control`: `-5.40` pp alarms (`37` resolved / `10` introduced), `-12` TP, `-6` cracks; threshold-free partial AUC over `2%–14%` alarms is null (`-0.01` pp overall) because native final-layer QFL gradients outweigh BAQR by `18x–975x` across `p in [0.25, 0.90]`.
  - `generic_hnm` vs. `baseline`: `-54.60` pp alarms (`273` resolved / `0` introduced), `-4.23` pp all-defect recall (`-150` TP), `-19.00` pp crack recall (`-53` cracks).
- **Confidence-only HNM parity & Stage-1 variance:** Simple confidence-only `generic_hnm` matches EL-structural weighting variants at matched alarm budgets; two code-identical EL-HNM Stage-1 warmups share only `235/300` mined cells (`21.7%` churn), nearly matching the `224/300` (`25.3%` churn) turnover between `generic_hnm` and `el_hnm`.

Native COCO AP values were computed with the original MMDetection evaluator and are archived in [reference/native_coco_ap.json](reference/native_coco_ap.json). This repository's offline evaluation package reconstructs fixed-threshold counts, retrospective threshold sweeps (`s in {0.25, 0.35, 0.50, 0.60, 0.65, 0.75}`), and paired-event tables from saved post-NMS predictions.

## Install and test

Python 3.9+ is supported for the offline evaluation and verification suite (independent of the original PyTorch/MMDetection training stack):

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e '.[test]'
python -m pytest -q
```

Install `.[loss]` as well to run the CPU-only synthetic PyTorch gradient tests for `losses/baqr_loss.py` and `losses/bce_neg_auxiliary.py`.

## Recalculate the 9-model results

With authorized access to the PVEL-AD evaluation manifests and saved predictions, arrange the private inputs outside the repository:

```text
validation-data/
  manifests/
    defects.json
    good.json
  predictions/
    baseline/{defects,normals}.jsonl.gz
    clean_control/{defects,normals}.jsonl.gz
    plain_baqr/{defects,normals}.jsonl.gz
    entropy_baqr/{defects,normals}.jsonl.gz
    bce_top50/{defects,normals}.jsonl.gz
    generic_hnm/{defects,normals}.jsonl.gz
    el_hnm/{defects,normals}.jsonl.gz
    el_hnm_baqr/{defects,normals}.jsonl.gz
    reduced_el_hnm/{defects,normals}.jsonl.gz
```

Run:

```bash
baqr-recompute \
  --data-root ../validation-data \
  --out results/recomputed \
  --expected reference/expected_results.json
```

To plot the retrospective threshold curves (`s in {0.25, 0.35, 0.50, 0.60, 0.65, 0.75}`):

```bash
python -m pip install -e '.[plot]'
python scripts/plot_thresholds.py \
  --csv results/recomputed/threshold_points.csv \
  --out results/recomputed/thresholds.png
```

See [docs/DATA.md](docs/DATA.md) for input schemas and [reference/manuscript_results.csv](reference/manuscript_results.csv) for aggregated table values.

## Checkpoints and integrity verification

All 9 selected checkpoints (`4,386,538,021` bytes each) are identified by SHA-256 in [reference/checkpoints.json](reference/checkpoints.json) and [docs/MODELS.md](docs/MODELS.md):

| Model ID | Group | Zenodo filename | Selected epoch | Parity |
|---|---|---|---|---|
| `baseline` | Anchor | `0.baseline.pth` | ep. 18 | Pass |
| `clean_control` | Exp. 1 | `1.clean_control.pth` | ep. 16 | Pass |
| `plain_baqr` | Exp. 1 | `2.baqr_only.pth` | ep. 16 | Pass |
| `entropy_baqr` | Exp. 1 | `3.baqr_entropy_only.pth` | ep. 9 | Flagged* |
| `bce_top50` | Exp. 1 | `Top-50 negative BCE.pth` | ep. 9 | Pass |
| `generic_hnm` | Exp. 2 | `4.generic_hnm.pth` | S2 12 | Pass |
| `el_hnm` | Exp. 2 | `5.el_hnm.pth` | S2 11 | Pass |
| `el_hnm_baqr` | Exp. 2 | `6.el_hnm_baqr.pth` | S2 10 | Flagged* |
| `reduced_el_hnm` | Exp. 2 | `7.el_hnm_reduced.pth` | S2 13 | Pass |

Verify local or downloaded checkpoint weights by SHA-256:

```bash
python scripts/verify_checkpoint_files.py --directory /path/to/checkpoints
```

Verify the published Zenodo v2.0.0 metadata (`12` files = 9 `.pth` + 3 companion files, `resource_type != figure`):

```bash
python scripts/verify_zenodo_record.py
```

Regenerate Zenodo companion files (`model_manifest.json`, `SHA256_BY_MODEL.tsv`, `README.md`) from hash-verified checkpoints:

```bash
python scripts/prepare_zenodo_files.py \
  --checkpoint-dir /path/to/checkpoints \
  --out /path/to/zenodo-companion
```
