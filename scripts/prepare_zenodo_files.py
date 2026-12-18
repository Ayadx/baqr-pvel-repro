#!/usr/bin/env python3
"""Build Zenodo companion metadata using the *actual* names of verified .pth checkpoints.

Example:
    python scripts/prepare_zenodo_files.py \
        --checkpoint-dir /path/to/checkpoints --out /path/to/zenodo-companion

Neither checkpoint contents nor filenames are changed.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from verify_checkpoint_files import DEFAULT_REFERENCE, match_folder, match_paths

MANUSCRIPT_TITLE = (
    "False-alarm suppression and defect-sensitivity trade-offs in "
    "electroluminescence inspection of crystalline-silicon photovoltaic cells"
)
TARGET_JOURNAL = "Solar Energy Materials and Solar Cells"
AUTHORS = [
    "Nouamane Ayadi",
    "Yassine Chaibi",
    "Badr Elkari",
    "Mohamed Benslimane",
]

LABELS = {
    'baseline': 'Defect-only baseline',
    'clean_control': 'Clean control (QFL)',
    'plain_baqr': 'Plain BAQR',
    'entropy_baqr': 'Entropy BAQR* (secondary, parity-flagged)',
    'bce_top50': 'Top-50 negative BCE',
    'generic_hnm': 'Generic HNM (confidence-only)',
    'el_hnm': 'EL-HNM (ridge/grid/texture)',
    'el_hnm_baqr': 'EL-HNM + BAQR* (secondary, parity-flagged)',
    'reduced_el_hnm': 'Reduced EL-HNM (texture-only)',
}


def generate(reference_path: Path, checkpoint_dir: Path | None, output_dir: Path,
             *, checkpoint_files: list[Path] | None = None) -> dict:
    reference = json.loads(Path(reference_path).read_text(encoding='utf-8'))
    if checkpoint_files is not None:
        matched = match_paths(checkpoint_files, reference)
    else:
        matched = match_folder(checkpoint_dir, reference)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    version = str(reference.get('version', '2.0.0'))
    doi = reference['doi']
    previous_doi = reference.get('previous_version_doi')
    concept_doi = reference.get('concept_doi')

    manifest = {
        'resource_type': 'Model',
        'title': 'BAQR: Trained Co-DINO Checkpoints for Photovoltaic Electroluminescence Inspection',
        'manuscript_title': MANUSCRIPT_TITLE,
        'target_journal': TARGET_JOURNAL,
        'authors': AUTHORS,
        'doi': doi,
        'version': version,
        'model_family': 'Co-DETR / Co-DINO ViT-L (5-scale, 1,500 matching queries)',
        'seed': 4,
        'checkpoint_selection': (
            'Highest validation AP50 on 175 annotated validation images '
            '(1-stage runs: 30 epochs; 2-stage HNM runs: 10-epoch Stage-1 warmup + 20-epoch Stage-2 fine-tuning)'
        ),
        'labels': 12,
        'data_origin': 'PVEL-AD / EL2021; image data not redistributed',
        'models': {},
        'reference': {
            'good_evaluation_images': 500,
            'defect_evaluation_images': 2000,
            'annotated_objects': 3550,
            'crack_annotations': 279,
            'score_threshold': 0.25,
            'classwise_hard_nms_iou': 0.5,
            'greedy_class_aware_matching_iou': 0.5,
        },
    }
    if previous_doi:
        manifest['previous_version_doi'] = previous_doi
    if concept_doi:
        manifest['concept_doi'] = concept_doi

    tsv_lines = ['model_id\tfilename\tsha256']
    rows = []
    for model, data in reference['models'].items():
        path = matched[model]
        filename = path.name
        sha = data['sha256']
        epoch = int(data['epoch'])
        group = data.get('group', '')
        schedule = data.get('schedule', '1-stage')
        epoch_label = data.get('epoch_label', f'ep. {epoch}')
        parity_status = data.get('parity_status', 'pass')
        entry = {
            'filename': filename,
            'group': group,
            'schedule': schedule,
            'epoch': epoch,
            'epoch_label': epoch_label,
            'parity_status': parity_status,
            'sha256': sha,
            'size_bytes': path.stat().st_size,
        }
        if data.get('parity_note'):
            entry['parity_note'] = data['parity_note']
        manifest['models'][model] = entry
        tsv_lines.append(f'{model}\t{filename}\t{sha}')
        label = LABELS.get(model, model)
        parity_txt = 'Flagged*' if parity_status == 'flagged' else 'Pass'
        rows.append(f'| `{model}` | {label} | {group} | `{filename}` | {epoch_label} | {parity_txt} |')

    doi_lines = [f'**Zenodo DOI (v{version}):** `{doi}`']
    if concept_doi:
        doi_lines.append(f'**Concept DOI (cite all versions):** `{concept_doi}`')
    if previous_doi:
        doi_lines.append(f'**Previous v1 release DOI:** `{previous_doi}`')
    doi_block = '  \n'.join(doi_lines)

    readme = f"""# BAQR: Trained Co-DINO Checkpoints for Photovoltaic Electroluminescence Inspection

This archive provides all {len(manifest['models'])} trained 5-scale ViT-L Co-DETR/Co-DINO checkpoints accompanying the manuscript *{MANUSCRIPT_TITLE}* (target journal: *{TARGET_JOURNAL}*; authors: {', '.join(AUTHORS)}).

{doi_block}  
**Release version:** `{version}`  
**Resource type:** `Model`  
**Training seed:** `4`

## Checkpoint files

| Model ID | Configuration | Group | Filename | Selected epoch | Parity (0.003 tol.) |
|---|---|---|---|---|---|
{chr(10).join(rows)}

\\*Secondary parity-flagged checkpoints (excluded from confirmatory claims): `entropy_baqr` showed an unresolved validation-parity discrepancy (`0.672/0.899` vs. archived `0.665/0.885`), and `el_hnm_baqr` differed by `0.004` on validation AP75 alone (exact match on AP and AP50).

## Training regimes and evaluation summary

All {len(manifest['models'])} checkpoints share the 5-scale ViT-L Co-DINO architecture (12 defect classes, 1,500 matching queries, seed 4), the shared annotated split (`715` defective training images with `1,496` objects; `175` validation images with `390` objects), and checkpoint selection by highest validation AP50.

- **Anchor (`baseline`):** 1-stage 30-epoch defect-only training (`0` healthy cells).
- **Experiment 1 (matched loss study):** `clean_control` (native QFL), `plain_baqr`, `entropy_baqr*`, and `bce_top50` trained on the exact same `715` defective + `100` randomly drawn healthy cells for 30 epochs.
- **Experiment 2 (two-stage HNM):** `generic_hnm`, `el_hnm`, `el_hnm_baqr*`, and `reduced_el_hnm` trained with an identical 10-epoch Stage-1 defect-only warmup, mining the top-`300` hardest cells from the `900`-cell candidate healthy pool, followed by 20-epoch Stage-2 fine-tuning on `715 + 300` cells.

Evaluated on the frozen held-out PVEL-AD cohorts (`2,000` defective cells with `3,550` annotations and `279` cracks; `500` unseen healthy cells) at `s = 0.25`, healthy-cell alarms drop by **55.0 percentage points** (`56.4%` in `baseline` to `1.4%` in `el_hnm`) while native COCO AP spans only **0.048** (`0.558`–`0.606`). Precommitted pairwise contrasts: `plain_baqr` vs. `clean_control` (`-5.40` pp alarms, `37` resolved / `10` introduced, `-12` TP, `-6` cracks) and `generic_hnm` vs. `baseline` (`-54.60` pp alarms, `273` resolved / `0` introduced, `-4.23` pp all-defect recall, `-19.00` pp crack recall).

## Changelog (v{version})

- Expanded the checkpoint archive from the initial v1 release (`{previous_doi or 'previous release'}`) to include all four Experiment 2 two-stage HNM checkpoints (`4.generic_hnm.pth`, `5.el_hnm.pth`, `6.el_hnm_baqr.pth`, `7.el_hnm_reduced.pth`), bringing the archive to all {len(manifest['models'])} manuscript models (`12` total files including companion metadata).
- Updated manuscript metadata, per-model parity status flags, and companion SHA-256 verification manifests.

## Verify file integrity

From the accompanying GitHub repository (`baqr-pvel-repro`), run:

```bash
python scripts/verify_checkpoint_files.py --directory /path/to/checkpoints
```

`SHA256_BY_MODEL.tsv` and `model_manifest.json` bind each `model_id` to its exact filename, byte size (`4,386,538,021` bytes per `.pth`), and SHA-256 digest. Model identity is determined by SHA-256 regardless of filename. PVEL-AD images and image-level predictions are not redistributed in this archive; obtain access to PVEL-AD images from the original dataset provider.
"""
    (output_dir / 'README.md').write_text(readme, encoding='utf-8')
    (output_dir / 'model_manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    (output_dir / 'SHA256_BY_MODEL.tsv').write_text('\n'.join(tsv_lines) + '\n', encoding='utf-8')
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--checkpoint-dir', type=Path, help='Folder containing all nine .pth checkpoints')
    src.add_argument('--checkpoint-files', type=Path, nargs='+', help='Explicit paths to all nine .pth checkpoints')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    args = ap.parse_args()
    try:
        manifest = generate(args.reference, args.checkpoint_dir, args.out,
                            checkpoint_files=args.checkpoint_files)
    except ValueError as exc:
        ap.exit(1, f'FAIL: {exc}\n')
    for model, item in manifest['models'].items():
        print(f'{model:<15} {item["filename"]}')
    print(f'PASS: all {len(manifest["models"])} checkpoints matched by SHA-256; companion files generated.')


if __name__ == '__main__':
    main()
