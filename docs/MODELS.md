# Model checkpoints (v2.0.0 — all 9 models)

Nine 5-scale ViT-L Co-DETR/Co-DINO checkpoints (`4,386,538,021` bytes each) accompany the manuscript *False-alarm suppression and defect-sensitivity trade-offs in electroluminescence inspection of crystalline-silicon photovoltaic cells* (*Solar Energy Materials and Solar Cells*).

- **Zenodo v2.0.0 DOI:** [10.5281/zenodo.25399019](https://doi.org/10.5281/zenodo.25399019)
- **Zenodo Concept DOI (cite all versions):** [10.5281/zenodo.24160246](https://doi.org/10.5281/zenodo.24160246)
- **Previous v1 release DOI:** [10.5281/zenodo.24160247](https://doi.org/10.5281/zenodo.24160247)

| Model ID | Group | Schedule | Zenodo filename | Selected epoch | Parity (0.003 tol.) | Expected SHA-256 |
|---|---|---|---|---|---|---|
| `baseline` | Anchor (0 healthy) | 1-stage | `0.baseline.pth` | ep. 18 | Pass | `c4c6812a3ca46bc404571c3fa694afc76e39801f3e0305b0bb79727b2be91d16` |
| `clean_control` | Exp. 1 (100 healthy) | 1-stage | `1.clean_control.pth` | ep. 16 | Pass | `3fc5eea6b2d5f415b57c5082a7cf90ca96da509d1eeb3e754046f4f7ec6a54a8` |
| `plain_baqr` | Exp. 1 (100 healthy) | 1-stage | `2.baqr_only.pth` | ep. 16 | Pass | `3150b1b8d615fa5ffa29e941d9d8ee733ade3b000faa950b67f129a8aab5b5bd` |
| `entropy_baqr` | Exp. 1 (100 healthy) | 1-stage | `3.baqr_entropy_only.pth` | ep. 9 | Flagged* | `a3c159d28c0d816d073822832da5923ebd24c9f243f94adac99577d3a04582b2` |
| `bce_top50` | Exp. 1 (100 healthy) | 1-stage | `Top-50 negative BCE.pth` | ep. 9 | Pass (`AP50` delta `0.001`) | `852b8aaef7f098581ae7579986fce65adc3a63b3fc0fddab90d18c90efc45bdb` |
| `generic_hnm` | Exp. 2 (300 mined) | 2-stage | `4.generic_hnm.pth` | S2 12 | Pass | `e4e3111df29f21b34fa7e989783ffc3388d5b3021ef216b3189672820723cc00` |
| `el_hnm` | Exp. 2 (300 mined) | 2-stage | `5.el_hnm.pth` | S2 11 | Pass | `7822abc6ebad0cdb499e99667529ff659c595188f80b00cde368414694de1bb4` |
| `el_hnm_baqr` | Exp. 2 (300 mined) | 2-stage | `6.el_hnm_baqr.pth` | S2 10 | Flagged* | `8455609643fb160c6b0a04433162fb7b298a876f0e984393fa135c2bd70bad04` |
| `reduced_el_hnm` | Exp. 2 (300 mined) | 2-stage | `7.el_hnm_reduced.pth` | S2 13 | Pass | `dfe6c088670ad4e8793a47b7294581798f4ca4def06c1b81b3a95dadd0b27e5d` |

\\*Secondary parity-flagged checkpoints (excluded from confirmatory claims): `entropy_baqr` showed an unresolved epoch-9 validation discrepancy (`0.672/0.899` vs. archived `0.665/0.885`), and `el_hnm_baqr` shifted by `0.004` on validation AP75 alone (exact match on AP and AP50).

The SHA-256 digest, rather than the filename, uniquely identifies every checkpoint. All 9 checkpoints have identical serialized file size (`4,386,538,021` bytes) and match the verification ledger in Supplementary Table S2.

## Verify files after download

Check all 9 checkpoints in a folder:

```bash
python scripts/verify_checkpoint_files.py --directory /path/to/checkpoints
```

Check a single checkpoint:

```bash
python scripts/verify_checkpoint_files.py --model generic_hnm --file /path/to/4.generic_hnm.pth
```

Inspect Zenodo v2.0.0 record metadata (`12` files = 9 `.pth` + `model_manifest.json`, `SHA256_BY_MODEL.tsv`, `README.md`):

```bash
python scripts/verify_zenodo_record.py
```

Regenerate Zenodo companion files from local hash-verified weights:

```bash
python scripts/prepare_zenodo_files.py \
  --checkpoint-dir /path/to/checkpoints \
  --out /path/to/zenodo-companion
```

The generator identifies each model strictly by SHA-256 and never renames or modifies any `.pth` file. PVEL-AD images and image-level predictions are not distributed in this repository.
