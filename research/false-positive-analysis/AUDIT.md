# Audit and change log — false-positive analysis

Date: 2026-11-30. Scope: `ednhemo/research/` (the published research pack).

## 1. What was found

The analysis folder existed but contained no implementation or result:

```
research/false-positive-analysis/
├── ground_truth/     (empty)
├── predictions/      (empty)
├── result/           (empty)
└── readme.md         ("result should appeare here")
```

The only implementation was `research/Tools/analyze_false_positives.py`
(capital `T`). On a case-sensitive filesystem or in the Kaggle/Linux clone the
path advertised in the task, `research/tools/...`, does not resolve.

The script itself was written for a generic pair of already aligned folders and
did not match this project:

1. It required **exactly** the same scan IDs in `--gt-dir` and `--pred-dir`.
   Here the GT folder has 192 scans while predictions have 96 (the official
   test split), so every run aborted.
2. It used `pred` header zooms for voxel volume; `evaluation_commune.py` uses
   the **GT** header.
3. It filtered predicted components below 0.01 mL **before** matching. The
   official protocol detects a GT lesion from any raw predicted voxel, so 12
   (socle) and 9 (variante) GT lesions were wrongly reported missed.
4. It counted a significant predicted component as FP when it did not overlap a
   **filtered** GT component. The official rule compares against the raw GT
   binary, so components touching sub-0.01 mL annotations were wrongly counted
   as FP (1 extra for socle, 2 for variante).
5. It had no way to restrict the run to the official test split, no per-config
   output convention and no check against the published per-scan results.

Data audit:

| Candidate | Verdict |
|---|---|
| `masques/{socle,variante}` | **Official predictions** — reproduce Dice 0.510/0.540 and FA/scan 3.4271/3.7812 exactly |
| `kaggle_predictions/predictions/*` | Transposed `(Z, 512, 512)`, older export; not used |
| `tmp_eval_local/pred_*` | Earlier preview (Dice 0.520/0.483); not used |
| `tmp_eval_local/ref_test` | Correct 96-scan GT subset, but `data/label_192/ground truths` is the source of truth |

Model checkpoints (`src/ednhemo/weights/*.pt`) and `evaluation_commune.py`
were **not modified**.

## 2. Changes made

| File | Change |
|---|---|
| `research/tools/analyze_false_positives.py` | New adapted implementation (replaces `research/Tools/...`, removed to avoid duplicate code on a case-insensitive checkout). |
| `research/false-positive-analysis/readme.md` | Rewritten: inputs, protocol, run commands, outputs, results, limitations. |
| `research/false-positive-analysis/result/socle/*` | Generated artefacts. |
| `research/false-positive-analysis/result/variante/*` | Generated artefacts. |
| `research/false-positive-analysis/result/comparison.json` | Socle vs variante summary. |
| `research/false-positive-analysis/AUDIT.md` | This document. |
| Empty `ground_truth/` and `predictions/` placeholders | Removed; the tool reads the real project folders. |

Behaviour changes in the script:

- Reproduces the official matching and FP rules verbatim (raw prediction for
  detection, raw GT binary for FP, GT header spacing).
- `--scan-list` (default `preprocessed/test_list.json`) selects the 96 test
  scans from the 192-scan GT folder.
- `--configs socle variante` resolves `masques/<config>`, writes
  `result/<config>/` and a cross-config `comparison.json`.
- Explicit `--pred-dir/--gt-dir/--out-dir` still works for one configuration.
- `--official-csv` adds a `validation` block comparing per-scan
  `nb_lesions`, `nb_detectees` and `nb_fausses_alarmes` with the published CSV.
- New diagnostics: `detected_by_subthreshold_prediction`,
  `n_predicted_components_overlapping_ignored_gt`, `n_predicted_components_all`,
  FP size class, mean/median FP volume.
- Affine mismatch aborts by default (shapes must match); `--no-affine-check`
  exists for diagnostic runs.

## 3. Validation evidence

Run:

```bash
python research/tools/analyze_false_positives.py --configs socle variante
```

Each report JSON contains `validation.ok = true` and these totals:

| Config | nb_lesions | nb_detectees | nb_fausses_alarmes | Official match |
|---|---:|---:|---:|---|
| socle | 864 | 362 | 329 | exact (0 scan mismatches) |
| variante | 864 | 381 | 363 | exact (0 scan mismatches) |

Cross-check with `evaluation_commune.py` on `masques/` + the 96 GT scans:

| Config | Dice | Sensitivity | FA/scan |
|---|---:|---:|---:|
| socle | 0.5098 | 0.4190 | 3.4271 |
| variante | 0.5399 | 0.4410 | 3.7812 |

These are the values published in `research/README.md` and `research/results/`.

## 4. Generated files

For each of `socle` and `variante`:

- `false_positives.csv` — 329 / 363 rows
- `lesion_matching.csv` — 864 rows each
- `false_positive_heatmap.png` — valid PNG, 180 dpi
- `false_positive_report.json` — full per-scan report + validation block

Plus `result/comparison.json`.

## 5. Not done (by design)

- No retraining, no checkpoint edits, no re-inference.
- No change to `evaluation_commune.py` or to the official result CSVs.
- No anatomical coordinate mapping: the scans do not share one grid, so the
  heatmap stays in normalized voxel space.