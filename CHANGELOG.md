# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.2] - 2026-11-30

### Added

- Lesion-level false-positive analysis under `research/false-positive-analysis/`:
  `false_positives.csv`, `lesion_matching.csv`, a centroid heatmap and a JSON
  report for both `socle` and `variante`, plus a socle/variante comparison.
- `research/tools/analyze_false_positives.py`, which reproduces the official
  `evaluation_commune.py` protocol exactly and validates its per-scan counts
  against the published results.
- `research/false-positive-analysis/AUDIT.md` documenting the data audit,
  the protocol fixes and the validation evidence.

### Fixed

- False-positive matching now follows the official rule: detection uses any raw
  predicted voxel, and false positives are tested against the raw GT binary
  (including annotations below 0.01 mL).
- Voxel volume is read from the GT header, as in the official evaluation.
- The analysis picks the 96-scan official test split instead of requiring the
  full 192-scan GT folder and the 96 predictions to be paired.

## [0.1.1] - 2026-11-27

### Fixed

- Absolute links in the README so the PyPI project page resolves the license,
  citation and research links instead of pointing inside the PyPI domain.

## [0.1.0] - 2026-11-27

### Added

- First public release of `ednhemo`.
- `socle` (reference) and `variante` (lot G, small-lesion oversampling)
  checkpoints bundled in the wheel — no download required.
- `analyze()` Python API: NIfTI scan or 2D image in, lesions and mask out.
- `ednhemo` CLI with `--model`, `--threshold`, `--device`, `--json` and
  `--list-models`.
- Lesion-by-lesion report: volume in mL, size class, slice, voxel count and
  mean confidence.
- Outputs: `mask.nii.gz`, `lesions.csv`, `summary.json`, `overlay.png`.
- Exact reproduction of the training preprocessing: `[-40, 120]` HU window,
  `(v - 40) / 80` normalization, 512 × 512 slices, 0.5 threshold.
- Test suite (27 tests) and GitHub Actions CI.
