# Method and evaluation protocol

## Detector architecture and partitioned design

All **9** models fine-tune the same COCO-pretrained 5-scale ViT-L Co-DETR/Co-DINO detector (12 PV-EL defect classes, 1,500 matching decoder queries, seed **4**). Native Co-DINO query classification uses Quality Focal Loss (QFL, `beta = 2`, weight `1.0`) across all 6 decoder layers, the transformer encoder, and dense RPN/RoI/ATSS heads (weighted `12x`), so every unmatched query on an empty-annotated healthy wafer already receives dense negative supervision.

All models share the same PVEL-AD annotated development split (**715** defective training images / `1,496` objects; **175** validation images / `390` objects; `10` byte-duplicate validation files removed) and a **900**-cell candidate healthy pool (`100` dev empty cells). Optimization uses AdamW (base learning rate `1e-4`, backbone multiplier `0.1`, weight decay `0.01`, gradient clip `0.3`, cosine decay to `1e-6`, effective batch size `16`, nominal `720`-px input scale). Checkpoints are selected strictly by maximum validation AP50. The historical training stack used Python 3.8.10, PyTorch 1.11.0, CUDA 11.3, `mmcv-full` 1.5.0, and MMDetection 2.25.3.

To avoid confounded cross-regime claims, the 9 checkpoints are partitioned into three bounded groups:

1. **Anchor (`baseline`):** 1-stage 30-epoch defect-only training (`0` healthy cells; selected ep. `18`).
2. **Experiment 1 (matched 100-healthy-cell loss study):** `clean_control` (native QFL only, ep. `16`), `plain_baqr` (ep. `16`), `entropy_baqr*` (ep. `9`), and `bce_top50` (ep. `9`). All four share the exact same `715` defective + `100` randomly drawn healthy cells (`12.3%` healthy batch share) and a single-stage 30-epoch schedule.
3. **Experiment 2 (two-stage 300-mined-healthy-cell HNM):** `generic_hnm` (S2 ep. `12`), `el_hnm` (S2 ep. `11`), `el_hnm_baqr*` (S2 ep. `10`), and `reduced_el_hnm` (S2 ep. `13`). Each runs an identical 10-epoch defect-only Stage-1 warmup (auxiliary losses off), scores the `900`-cell healthy pool at `s > 0.25` to mine the top-`300` hardest cells (`29.6%` healthy batch share), and fine-tunes for 20 Stage-2 epochs on `715 + 300` cells under a restarted cosine schedule.

## Query-level negative auxiliaries and exact gradient scaling

For empty-annotated healthy images in a micro-batch (`M = |B_-| > 0`), let `z_iqc` be the final-decoder-layer matching-query logit (`q in {1..1500}`, excluding denoising queries), `p_iq = max_c sigmoid(z_iqc)`, and `S_K(i)` the top `K = 50` queries by `p_iq`:

- **Plain BAQR** ([`losses/baqr_loss.py`](../losses/baqr_loss.py), `lambda = 0.10`, `m = 0.05`):
  `L_BAQR = (0.10 / (M * K)) * sum_{i in B_-, q in S_K(i)} max(p_iq - 0.05, 0)`.
- **Entropy BAQR** (`baqr_entropy_enabled=True`, `gamma = 2.0`, `T = 1.0`): multiplies each hinge term by `(1 - H_iq)^2` using normalized 12-class softmax entropy `H_iq`.
- **Top-50 negative BCE** ([`losses/bce_neg_auxiliary.py`](../losses/bce_neg_auxiliary.py), `lambda = 0.10`, `K = 50`):
  `L_BCE50 = (0.10 / (M * K)) * sum_{i in B_-, q in S_K(i)} softplus(max_c z_iqc)`.

Exact differentiation with respect to the winning-class logit `z` (`M = 1`, analytical `N_pos = 3 * 1496 / 715 = 6.28`, median `6`, IQR `[4, 8]`) explains why final-layer auxiliaries do not move the non-finger or crack Pareto frontier: across all active detection scores (`p in [0.25, 0.90]`), native final-layer QFL alone outweighs Plain BAQR by **18.1x** (`p = 0.25`) to **975x** (`p = 0.90`) — i.e., **18x–975x** — and outweighs Top-50 BCE by **13.6x–97.5x**. Below `p ~ 0.065`, Top-50 BCE's linear `O(p)` decay overtakes QFL's cubic `O(p^3)` decay (`2.7x` at `p = 0.04`), shifting default-cutoff calibration without lifting the frontier.

## Two-stage hard-negative mining and Stage-1 nondeterminism

In Experiment 2, `generic_hnm` ranks the 900 healthy candidates by confidence alone (`sum s_jr + 0.25 n_j + 0.50 max s_jr`), `el_hnm` weights each box score by normalized dark-ridge, grid-alignment, and `9x9` local-texture maps `(1.0, 0.5, 0.5)`, `reduced_el_hnm` isolates grain texture `(0.0, 0.0, 1.0)`, and `el_hnm_baqr*` adds Plain BAQR in Stage 2.

Across the four code-, seed-, data-, and loss-identical 10-epoch Stage-1 warmups, GPU floating-point nondeterminism produces a validation AP spread of `[0.661, 0.689]` (`SD = 0.012`) and causes two runs sharing the exact same EL-HNM equation (`el_hnm` and `el_hnm_baqr*`) to overlap on only **235/300** mined healthy cells (**21.7% churn**), nearly equal to the **224/300** overlap (**25.3% churn**) between `generic_hnm` and `el_hnm`. At matched low-alarm operating points, confidence-only `generic_hnm` matches every EL-structural weighting variant.

## Evaluation protocol and parity flags

Held-out evaluation uses frozen cohorts of **500 unseen healthy cells** and **2,000 randomly sampled official defect-test images** (`3,550` annotations; `2,320` fingers [65.4%]; `279` cracks). Fixed-operating-point inference applies `720`-px resize, score cutoff `s >= 0.25`, classwise hard NMS at IoU `0.50` (300-box cap), and confidence-ordered class-aware greedy matching at IoU `>= 0.50`. Retrospective score sweeps in `baqr-recompute` evaluate `s in {0.25, 0.35, 0.50, 0.60, 0.65, 0.75}` (including `s = 0.60`, the 3.6% binomial upper-bound comparator for `clean_control`).

Across all 9 models at `s = 0.25`, healthy-cell alarms drop by **55.0 pp** (`56.4%` to `1.4%`) across a **0.048** COCO AP span (`0.558`–`0.606`). Non-HNM healthy-cell false boxes are `93.8%`–`97.6%` linear (`94.9%`, `94/99`, in `entropy_baqr*`); macroscopic defect classes stay `93.3%`–`100.0%` invariant (`black_core` max `98.3%`), whereas HNM `thick_line` recall spans `74.9%`–`82.6%` and `crack` recall falls from `86.38%` to `56.99%`–`64.87%` almost solely via complete background suppression (`IoU < 0.10`). Native COCO AP values are stored in [`reference/native_coco_ap.json`](../reference/native_coco_ap.json).

Two secondary checkpoints failed the `0.003` development-validation parity audit (Supplementary Table S2) and carry asterisks (`*`):

- `entropy_baqr*`: observed validation AP/AP50 `0.672/0.899` vs. archived epoch-9 log `0.665/0.885`.
- `el_hnm_baqr*`: observed validation AP75 `0.772` vs. archived `0.768` (`delta = 0.004`; exact match on AP and AP50).

Both are reported transparently for completeness and excluded from confirmatory claims. All bootstrap CIs (`10,000` paired image-clustered replicates) and exact two-sided McNemar tests condition on fixed seed-4 checkpoints within PVEL-AD.
