# Evaluation inputs

PVEL-AD image data should be obtained from the [original dataset project](https://github.com/binyisu/PVEL-AD) under the provider's access conditions. This repository distributes neither the original EL images nor image-level experimental data.

To recalculate manuscript metrics across all **9** models, supply the frozen study cohorts as COCO-style JSON manifests:

- `manifests/defects.json` — 2,000 randomly sampled official defect-test images with 3,550 annotations (`2,320` fingers [65.4%], `401` black cores, `279` cracks, `203` horizontal dislocations, `167` thick lines, `135` short circuits, `28` vertical dislocations, `15` star cracks, and `2` corners; 0 instances of fragment, scratch, and printing error).
- `manifests/good.json` — 500 unseen healthy-labelled images with zero ground-truth annotations (verified disjoint from the 900-cell candidate healthy pool and 100-cell dev empty subset).

For each of the 9 study configurations (`baseline`, `clean_control`, `plain_baqr`, `entropy_baqr`, `bce_top50`, `generic_hnm`, `el_hnm`, `el_hnm_baqr`, `reduced_el_hnm`), supply two gzip-compressed JSON Lines files in `predictions/<model>/`: `defects.jsonl.gz` and `normals.jsonl.gz`. Each line contains one image identifier and its retained predictions:

```json
{"image_id": 1, "file_name": "example.jpg", "predictions": [{"category_id": 0, "score": 0.9, "bbox_xyxy": [10, 20, 50, 80]}]}
```

This is a format illustration, not a PVEL-AD example. Prediction records must match the manifest image order and IDs. Predictions must have undergone score filtering at `>= 0.25` and classwise hard NMS at IoU `0.50` (max 300 boxes per image) before being saved; `baqr-recompute` does not rerun detector inference or NMS. Retrospective threshold sweeps evaluate `s in {0.25, 0.35, 0.50, 0.60, 0.65, 0.75}` strictly on the preserved `s >= 0.25` predictions.

The CLI validates cohort sizes, annotation identifiers, prediction alignment, class IDs (`0..11`), and box geometry, and checks all 9 models and 6 paired contrasts against `reference/expected_results.json`. Passing `--models <subset>` runs any subset cleanly (skipping pairs whose models are absent), and `--allow-other-cohorts` disables the locked 500/2,000 cohort-size check for exploratory datasets.
