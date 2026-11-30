# False-positive analysis (EDNhemo, team 36, lot G)

Lesion-level analysis of the two official checkpoints on the 96 held-out test
scans of BHSD. The goal is to explain **where** the false alarms are, not to
recompute the official metrics: Dice, sensitivity and false alarms/scan stay
owned by `evaluation_commune.py` and `research/results/`.

## Canonical inputs (audited)

| Role | Source |
|---|---|
| Ground truth | `data/label_192/ground truths/` (192 scans, labels 0–5) |
| Test split | `preprocessed/test_list.json` (96 IDs) |
| Predictions `socle` | `masques/socle/` (96 NIfTI, `(512, 512, Z)`) |
| Predictions `variante` | `masques/variante/` (96 NIfTI, `(512, 512, Z)`) |
| Official reference | `ednhemo/research/results/resultats_{socle,variante}_scanners.csv` |

`kaggle_predictions/predictions/*` and `tmp_eval_local/pred_*` are **not** the
published prediction set: the Kaggle export is transposed `(Z, 512, 512)` and
`tmp_eval_local` is an earlier preview (Dice 0.520/0.483 instead of the
official 0.510/0.540). They are left untouched.

## Protocol reproduced

Exactly the rules of `evaluation_commune.py`:

- 26-connected 3-D components;
- a GT lesion counts only if it is ≥ 0.01 mL;
- a GT lesion is detected if **any** raw predicted voxel overlaps it;
- a predicted component is a false positive if it is ≥ 0.01 mL and touches
  **no** GT voxel at all, including GT annotations below 0.01 mL;
- voxel volume is read from the **GT** header.

## Run

```bash
# Both configurations, defaults discovered from the repository layout
python research/tools/analyze_false_positives.py --configs socle variante

# One configuration, explicit folders
python research/tools/analyze_false_positives.py \
    --pred-dir masques/socle \
    --gt-dir "data/label_192/ground truths" \
    --scan-list preprocessed/test_list.json \
    --official-csv ednhemo/research/results/resultats_socle_scanners.csv \
    --out-dir ednhemo/research/false-positive-analysis/result/socle
```

## Outputs

`result/<config>/` contains:

| File | Content |
|---|---|
| `false_positives.csv` | one row per false-positive component: scan, component id, slices, volume, voxels, centroid (voxel + normalized), size class |
| `lesion_matching.csv` | one row per GT lesion ≥ 0.01 mL: volume, centroid, detected flag, overlapping prediction ids, best overlap, sub-threshold-only flag |
| `false_positive_heatmap.png` | 2-D histogram of false-positive centroids in normalized voxel coordinates |
| `false_positive_report.json` | totals, protocol, per-scan breakdown and an `official validation` block |

`result/comparison.json` compares the two configurations on the same split.

## Results (96 scans, 864 GT lesions)

| Metric | `socle` | `variante` | Δ |
|---|---:|---:|---:|
| GT lesions detected | 362 (41.90 %) | 381 (44.10 %) | +1.99 pts |
| False-positive components | 329 | 363 | +34 |
| False alarms / scan | 3.4271 | 3.7812 | +0.3541 |
| Mean false-positive volume (mL) | 0.300 | 0.273 | — |
| Median false-positive volume (mL) | 0.077 | 0.080 | — |
| False positives < 0.1 mL | 186 | 204 | +18 |
| False positives 0.1–1 mL | 119 | 134 | +15 |
| False positives 1–5 mL | 24 | 24 | 0 |
| False positives > 5 mL | 0 | 1 | +1 |

Both configurations reproduce the official per-scan counts exactly
(864 / 362 / 329 and 864 / 381 / 363): the `validation.ok` flag is `true` in
both report JSON files.

### Protocol-sensitive findings

The first version of the script filtered predicted components **before**
matching, which under-counted detections by 12 (socle) and 9 (variante) and
over-counted false alarms by 1 and 2. These are GT lesions/predictions that
interact only through components below 0.01 mL; the official protocol ignores
that floor during matching. They are flagged explicitly in the outputs as
`detected_by_subthreshold_prediction` and
`n_predicted_components_overlapping_ignored_gt`.

## Limitations

- The heatmap uses normalized voxel coordinates, not an anatomical atlas.
- Masks are binary, so no per-component confidence is available.
- One seed and one official split; no cross-validation.
- Results are only comparable with the official 96-scan split at threshold 0.5.