#!/usr/bin/env python3
"""Lesion-level false-positive analysis for EDNhemo (team 36, lot G).

This tool reproduces the *official* held-out evaluation protocol of the
mini-project — ``evaluation_commune.py`` — and then extends it with the
lesion-level artefacts that protocol does not export: a per-component
false-positive table, an explicit ground-truth-to-prediction matching table,
a centroid heatmap and a JSON report.

Official protocol reproduced here (do not change these three rules):

* Components are 26-connected 3-D components (face, edge or corner).
* A ground-truth (GT) lesion is kept only when it is at least 0.01 mL; it is
  *detected* as soon as a single predicted voxel overlaps it. Every predicted
  voxel counts, even one that belongs to a predicted component below 0.01 mL.
* A predicted component is a false positive when it is at least 0.01 mL **and**
  it touches no GT voxel at all (including GT annotations below 0.01 mL).

The heatmap is drawn in *normalized voxel* coordinates, not anatomical
coordinates, because the test scans do not share one common voxel grid.

Examples
--------
Project layout (run from the repository root or from ``ednhemo/``)::

    # both configurations, official test split, defaults discovered from the repo
    python research/tools/analyze_false_positives.py --configs socle variante

    # one configuration against explicit folders
    python research/tools/analyze_false_positives.py \
        --pred-dir masques/socle \
        --gt-dir "data/label_192/ground truths" \
        --scan-list preprocessed/test_list.json \
        --out-dir research/false-positive-analysis/result/socle

Each run writes ``false_positives.csv``, ``lesion_matching.csv``,
``false_positive_heatmap.png`` and ``false_positive_report.json``. Passing
``--configs`` also writes a ``comparison.json`` next to the per-config folders.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage

# 26-connectivity: two voxels touching by a face, an edge or a corner share a component.
STRUCTURE = np.ones((3, 3, 3), dtype=bool)

# Component size floor imposed by the common protocol (mL).
MIN_VOLUME_ML = 0.01

CLASSES = ["< 0,1 mL", "0,1 à 1 mL", "1 à 5 mL", "> 5 mL"]
FP_COLUMNS = [
    "scan_id", "prediction_id", "slice_min", "slice_max", "volume_ml", "voxels",
    "confidence", "centroid_x", "centroid_y", "centroid_z",
    "normalized_x", "normalized_y", "normalized_z", "classe_taille",
]
MATCH_COLUMNS = [
    "scan_id", "gt_lesion_id", "gt_volume_ml", "gt_voxels",
    "gt_centroid_x", "gt_centroid_y", "gt_centroid_z", "detected",
    "matched_prediction_ids", "n_overlapping_predictions", "overlap_voxels",
    "best_prediction_id", "best_pair_overlap_voxels",
    "detected_by_subthreshold_prediction",
]


def classe_de_taille(volume_ml: float) -> str:
    if volume_ml < 0.1:
        return CLASSES[0]
    if volume_ml < 1:
        return CLASSES[1]
    if volume_ml < 5:
        return CLASSES[2]
    return CLASSES[3]


def find_project_root() -> Path:
    """Locate the repository root by looking for the ``data/label_192`` folder.

    The script may live in ``<root>/ednhemo/research/tools`` or in
    ``<root>/research/tools``; both are handled. Falls back to the CWD.
    """
    here = Path(__file__).resolve()
    for candidate in [here.parent, *here.parents]:
        if (candidate / "data" / "label_192").is_dir():
            return candidate
    return Path.cwd()


def label_components(mask: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Return the 26-connected label volume and one record per component."""
    labels, n = ndimage.label(mask, structure=STRUCTURE)
    components = []
    for lab in range(1, n + 1):
        coords = np.argwhere(labels == lab)
        components.append({
            "label": lab,
            "coords": coords,
            "voxels": int(len(coords)),
        })
    return labels, components


def to_records(components, voxel_ml, min_voxels):
    """Turn raw components into records, keeping only those >= ``min_voxels``."""
    records = []
    for comp in components:
        if comp["voxels"] < min_voxels:
            continue
        coords = comp["coords"]
        centre = coords.mean(axis=0)
        records.append({
            "id": len(records) + 1,
            "label": comp["label"],
            "coords": coords,
            "voxels": comp["voxels"],
            "volume_ml": float(comp["voxels"] * voxel_ml),
            "x": float(centre[0]), "y": float(centre[1]), "z": float(centre[2]),
            "slice_min": int(coords[:, 2].min()),
            "slice_max": int(coords[:, 2].max()),
        })
    return records


def analyse_scan(scan_id, pred_path, gt_path, min_volume_ml, check_affine=True):
    gt_img = nib.load(str(gt_path))
    pred_img = nib.load(str(pred_path))
    gt_mask = np.asarray(gt_img.dataobj) > 0
    pred_mask = np.asarray(pred_img.dataobj) > 0
    if gt_mask.shape != pred_mask.shape:
        raise ValueError(
            f"{scan_id}: prediction shape {pred_mask.shape} != GT shape {gt_mask.shape}"
        )
    affine_ok = bool(np.allclose(gt_img.affine, pred_img.affine, atol=1e-4))
    if check_affine and not affine_ok:
        raise ValueError(f"{scan_id}: prediction and GT affines differ")

    # Voxel size comes from the GT header, exactly like evaluation_commune.py.
    spacing = tuple(float(v) for v in gt_img.header.get_zooms()[:3])
    if len(spacing) != 3 or any(v <= 0 for v in spacing):
        raise ValueError(f"{scan_id}: invalid voxel spacing {spacing}")
    voxel_ml = float(np.prod(spacing)) / 1000.0
    min_voxels = min_volume_ml / voxel_ml

    gt_labels, gt_all = label_components(gt_mask)
    pred_labels, pred_all = label_components(pred_mask)
    gt = to_records(gt_all, voxel_ml, min_voxels)
    pred = to_records(pred_all, voxel_ml, min_voxels)

    # Significant-component label volumes (ids 1..len) used for split/merge detail.
    gt_sig = np.zeros(gt_mask.shape, dtype=np.int32)
    for g in gt:
        gt_sig[gt_labels == g["label"]] = g["id"]
    pred_sig = np.zeros(pred_mask.shape, dtype=np.int32)
    for p in pred:
        pred_sig[pred_labels == p["label"]] = p["id"]

    # ---- GT matching (official rule: any raw predicted voxel detects the lesion)
    matching = []
    for g in gt:
        rows, cols, deps = g["coords"][:, 0], g["coords"][:, 1], g["coords"][:, 2]
        detected = bool(pred_mask[rows, cols, deps].any())
        matched = np.unique(pred_sig[rows, cols, deps])
        matched = matched[matched > 0]
        overlap_best = 0
        counts = np.array([int((pred_sig[rows, cols, deps] == m).sum()) for m in matched])
        best_id = int(matched[np.argmax(counts)]) if matched.size else ""
        if matched.size:
            overlap_best = int(counts.max())
        matching.append({
            "scan_id": scan_id, "gt_lesion_id": g["id"],
            "gt_volume_ml": round(g["volume_ml"], 6), "gt_voxels": g["voxels"],
            "gt_centroid_x": round(g["x"], 2), "gt_centroid_y": round(g["y"], 2),
            "gt_centroid_z": round(g["z"], 2), "detected": detected,
            "matched_prediction_ids": ";".join(str(int(m)) for m in matched),
            "n_overlapping_predictions": int(matched.size),
            "overlap_voxels": int(np.logical_and(
                gt_mask[rows, cols, deps], pred_mask[rows, cols, deps]).sum()),
            "best_prediction_id": best_id,
            "best_pair_overlap_voxels": overlap_best,
            "detected_by_subthreshold_prediction": bool(detected and matched.size == 0),
        })

    # ---- False positives (official rule: >= min volume and no overlap with ANY GT voxel)
    false_positives = []
    n_ignored_gt = 0
    nx, ny, nz = pred_mask.shape
    for p in pred:
        rows, cols, deps = p["coords"][:, 0], p["coords"][:, 1], p["coords"][:, 2]
        if gt_mask[rows, cols, deps].any():
            # Not a false positive under the official rule. Count separately when the
            # only GT voxels it touches belong to annotations below the volume floor.
            if not (gt_sig[rows, cols, deps] > 0).any():
                n_ignored_gt += 1
            continue
        false_positives.append({
            "scan_id": scan_id, "prediction_id": p["id"],
            "slice_min": p["slice_min"], "slice_max": p["slice_max"],
            "volume_ml": round(p["volume_ml"], 6), "voxels": p["voxels"],
            "confidence": "",  # binary masks carry no probability map
            "centroid_x": round(p["x"], 2), "centroid_y": round(p["y"], 2),
            "centroid_z": round(p["z"], 2),
            "normalized_x": p["x"] / max(nx - 1, 1),
            "normalized_y": p["y"] / max(ny - 1, 1),
            "normalized_z": p["z"] / max(nz - 1, 1),
            "classe_taille": classe_de_taille(p["volume_ml"]),
        })

    detected = sum(int(r["detected"]) for r in matching)
    somme = gt_mask.sum() + pred_mask.sum()
    dice = 1.0 if somme == 0 else float(
        2.0 * np.logical_and(gt_mask, pred_mask).sum() / somme)

    return {
        "scan_id": scan_id, "shape": list(pred_mask.shape),
        "spacing_mm": list(spacing), "voxel_ml": voxel_ml, "affine_ok": affine_ok,
        "n_gt_lesions": len(gt), "n_detected_gt_lesions": detected,
        "n_missed_gt_lesions": len(gt) - detected,
        "n_predicted_components": len(pred),
        "n_predicted_components_all": len(pred_all),
        "n_predicted_components_overlapping_ignored_gt": n_ignored_gt,
        "n_false_positive_components": len(false_positives),
        "dice": round(dice, 6),
        "matching": matching, "false_positives": false_positives,
    }


def make_heatmap(rows, path):
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    if rows:
        h = ax.hist2d(
            [r["normalized_x"] for r in rows],
            [r["normalized_y"] for r in rows], bins=40,
        )
        fig.colorbar(h[3], ax=ax, label="False-positive component count")
    else:
        ax.text(.5, .5, "No false-positive components",
                ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel="Normalized voxel X (0-1)", ylabel="Normalized voxel Y (0-1)",
           title="EDNhemo false-positive centroid heatmap")
    ax.text(.01, -.17, "Normalized voxel coordinates; not an anatomical atlas map.",
            transform=ax.transAxes, fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_csv(path, rows, columns):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def index_folder(folder: Path) -> dict[str, Path]:
    files = {}
    for p in sorted(folder.iterdir()):
        if p.name.endswith(".nii.gz"):
            key = p.name[:-7]
        elif p.suffix == ".nii":
            key = p.stem
        else:
            continue
        if key in files:
            raise ValueError(f"Duplicate scan ID {key} in {folder}")
        files[key] = p
    return files


def load_scan_list(path: Path) -> list[str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = data.get("test", data) if isinstance(data, dict) else data
    return [str(x)[:-7] if str(x).endswith(".nii.gz") else
            (str(x)[:-4] if str(x).endswith(".nii") else str(x)) for x in ids]


def validate_against_official(scans, official_csv):
    """Compare per-scan counts with the official ``resultats_*_scanners.csv``."""
    import pandas as pd

    official = pd.read_csv(official_csv).set_index("scanner")
    mismatches = []
    for s in scans:
        name = s["scan_id"] + ".nii.gz"
        if name not in official.index:
            mismatches.append({"scan": s["scan_id"], "reason": "absent from official CSV"})
            continue
        row = official.loc[name]
        ours = (s["n_gt_lesions"], s["n_detected_gt_lesions"], s["n_false_positive_components"])
        theirs = (int(row["nb_lesions"]), int(row["nb_detectees"]), int(row["nb_fausses_alarmes"]))
        if ours != theirs:
            mismatches.append({"scan": s["scan_id"], "ours": ours, "official": theirs})
    totals_ours = {
        "nb_lesions": sum(s["n_gt_lesions"] for s in scans),
        "nb_detectees": sum(s["n_detected_gt_lesions"] for s in scans),
        "nb_fausses_alarmes": sum(s["n_false_positive_components"] for s in scans),
    }
    totals_official = {
        "nb_lesions": int(official["nb_lesions"].sum()),
        "nb_detectees": int(official["nb_detectees"].sum()),
        "nb_fausses_alarmes": int(official["nb_fausses_alarmes"].sum()),
    }
    return {
        "official_csv": str(official_csv),
        "ok": not mismatches and totals_ours == totals_official,
        "totals_ours": totals_ours, "totals_official": totals_official,
        "n_scan_mismatches": len(mismatches), "scan_mismatches": mismatches[:20],
    }


def run_config(config, pred_dir, gt_dir, scan_list, out_dir, min_volume_ml,
               check_affine=True, official_csv=None):
    pred_all, gt_all = index_folder(pred_dir), index_folder(gt_dir)
    if scan_list:
        wanted = list(scan_list)
        missing_pred = [s for s in wanted if s not in pred_all]
        missing_gt = [s for s in wanted if s not in gt_all]
        if missing_pred or missing_gt:
            raise SystemExit(
                f"[{config}] scan list not fully paired. Missing predictions: "
                f"{missing_pred[:5]}; missing GT: {missing_gt[:5]}")
        scans_ids = wanted
    else:
        scans_ids = sorted(set(pred_all) & set(gt_all))
        if not scans_ids:
            raise SystemExit(f"[{config}] no paired NIfTI masks found")
        print(f"[{config}] no scan list given: using {len(scans_ids)} paired scans "
              f"({len(pred_all)} predictions, {len(gt_all)} GT)")

    out_dir.mkdir(parents=True, exist_ok=True)
    scans, all_fp, all_matching = [], [], []
    for scan_id in scans_ids:
        result = analyse_scan(scan_id, pred_all[scan_id], gt_all[scan_id],
                              min_volume_ml, check_affine)
        scans.append({k: v for k, v in result.items()
                      if k not in ("matching", "false_positives")})
        all_matching.extend(result["matching"])
        all_fp.extend(result["false_positives"])

    save_csv(out_dir / "false_positives.csv", all_fp, FP_COLUMNS)
    save_csv(out_dir / "lesion_matching.csv", all_matching, MATCH_COLUMNS)
    make_heatmap(all_fp, out_dir / "false_positive_heatmap.png")

    n_gt = sum(s["n_gt_lesions"] for s in scans)
    n_detected = sum(s["n_detected_gt_lesions"] for s in scans)
    n_fp = len(all_fp)
    fp_by_class = {c: sum(1 for r in all_fp if r["classe_taille"] == c) for c in CLASSES}
    report = {
        "config": config,
        "title": "EDNhemo lesion-level false-positive analysis",
        "protocol": {
            "reference_script": "evaluation_commune.py (official, unmodified)",
            "connectivity": "26-connected 3D components",
            "minimum_component_volume_ml": min_volume_ml,
            "detection_rule": "GT lesion (>= min volume) detected when >=1 raw predicted voxel overlaps it.",
            "false_positive_rule": "Predicted component (>= min volume) is FP when it touches no GT voxel at all.",
            "voxel_volume_source": "GT NIfTI header zooms",
        },
        "inputs": {
            "predictions": str(pred_dir), "ground_truth": str(gt_dir),
            "scan_list": str(scan_list) if scan_list else None,
        },
        "n_scans": len(scans),
        "n_ground_truth_lesions": n_gt,
        "n_detected_ground_truth_lesions": n_detected,
        "n_missed_ground_truth_lesions": n_gt - n_detected,
        "lesion_sensitivity": round(n_detected / n_gt, 6) if n_gt else None,
        "n_predicted_components": sum(s["n_predicted_components"] for s in scans),
        "n_false_positive_components": n_fp,
        "false_positives_per_scan": round(n_fp / len(scans), 6) if scans else None,
        "false_positives_by_size_class": fp_by_class,
        "mean_false_positive_volume_ml": (
            round(float(np.mean([r["volume_ml"] for r in all_fp])), 6) if all_fp else None),
        "median_false_positive_volume_ml": (
            round(float(np.median([r["volume_ml"] for r in all_fp])), 6) if all_fp else None),
        "mean_dice": round(float(np.mean([s["dice"] for s in scans])), 6) if scans else None,
        "n_gt_lesions_detected_by_subthreshold_only": sum(
            1 for r in all_matching if r["detected_by_subthreshold_prediction"]),
        "n_predicted_components_overlapping_ignored_gt": sum(
            s["n_predicted_components_overlapping_ignored_gt"] for s in scans),
        "limitations": [
            "Paired masks must have identical shape; affines are checked but not resampled.",
            "Heatmap uses normalized voxel coordinates, not anatomical regions.",
            "Confidence is blank because binary masks contain no probability map.",
            "Predicted components overlapping a GT annotation below the volume floor are not "
            "counted as FP, following the official rule (raw GT binary).",
            "Metrics are only comparable on the official held-out test split, seed 36.",
        ],
        "per_scan": scans,
    }

    if official_csv is not None:
        report["validation"] = validate_against_official(scans, official_csv)

    (out_dir / "false_positive_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    summary = {
        "config": config, "scans": len(scans), "GT_lesions": n_gt,
        "detected_GT_lesions": n_detected,
        "lesion_sensitivity": report["lesion_sensitivity"],
        "false_positive_components": n_fp,
        "false_positives_per_scan": report["false_positives_per_scan"],
        "output_dir": str(out_dir),
    }
    if "validation" in report:
        summary["validation_ok"] = report["validation"]["ok"]
    return report, summary


def resolve_paths(args, root):
    """Resolve default project paths when they are not given explicitly."""
    gt_default = root / "data" / "label_192" / "ground truths"
    scan_default = root / "preprocessed" / "test_list.json"
    analysis_root = root / "ednhemo" / "research" / "false-positive-analysis"
    gt_dir = Path(args.gt_dir) if args.gt_dir else gt_default
    scan_list = Path(args.scan_list) if args.scan_list else (
        scan_default if scan_default.is_file() else None)
    return gt_dir, scan_list, analysis_root


def main():
    parser = argparse.ArgumentParser(
        description="Lesion-level false-positive analysis for EDNhemo")
    parser.add_argument("--pred-dir", type=Path,
                        help="folder of predicted .nii(.gz) masks (single-config mode)")
    parser.add_argument("--gt-dir", type=Path,
                        help="folder of GT masks (default: data/label_192/ground truths)")
    parser.add_argument("--scan-list", type=Path,
                        help="JSON list of scan IDs (default: preprocessed/test_list.json)")
    parser.add_argument("--out-dir", type=Path,
                        help="output folder (single-config mode)")
    parser.add_argument("--config", help="label for the run, e.g. socle or variante")
    parser.add_argument("--configs", nargs="+", metavar="CONFIG",
                        help="run several configs from <root>/masques/<CONFIG> "
                             "and write a comparison.json")
    parser.add_argument("--min-volume-ml", type=float, default=MIN_VOLUME_ML)
    parser.add_argument("--official-csv", type=Path,
                        help="official resultats_*_scanners.csv used to validate counts")
    parser.add_argument("--no-affine-check", action="store_true",
                        help="do not abort when prediction and GT affines differ")
    args = parser.parse_args()

    if args.min_volume_ml < 0:
        parser.error("--min-volume-ml must be >= 0")
    if not args.pred_dir and not args.configs:
        parser.error("provide --pred-dir (single config) or --configs a b ...")

    root = find_project_root()
    gt_dir, scan_list, analysis_root = resolve_paths(args, root)
    if not gt_dir.is_dir():
        parser.error(f"GT directory not found: {gt_dir}")
    scan_ids = load_scan_list(scan_list) if scan_list else None
    check_affine = not args.no_affine_check

    results = []
    if args.configs:
        for config in args.configs:
            pred_dir = Path(args.pred_dir) if args.pred_dir else root / "masques" / config
            if not pred_dir.is_dir():
                parser.error(f"predictions not found for '{config}': {pred_dir}")
            official = args.official_csv or (
                root / "ednhemo" / "research" / "results"
                / f"resultats_{config}_scanners.csv")
            official = official if Path(official).is_file() else None
            out_dir = (Path(args.out_dir) if args.out_dir else
                       analysis_root / "result" / config)
            report, summary = run_config(
                config, pred_dir, gt_dir, scan_ids, out_dir,
                args.min_volume_ml, check_affine, official)
            results.append((report, summary))
            print(json.dumps(summary, indent=2))
        comparison = {
            "note": "False-positive focused comparison. Official metrics remain "
                    "in ednhemo/research/results (evaluation_commune.py).",
            "configs": {r["config"]: {
                "n_scans": r["n_scans"],
                "n_ground_truth_lesions": r["n_ground_truth_lesions"],
                "n_detected_ground_truth_lesions": r["n_detected_ground_truth_lesions"],
                "lesion_sensitivity": r["lesion_sensitivity"],
                "n_false_positive_components": r["n_false_positive_components"],
                "false_positives_per_scan": r["false_positives_per_scan"],
                "mean_false_positive_volume_ml": r["mean_false_positive_volume_ml"],
                "false_positives_by_size_class": r["false_positives_by_size_class"],
                "validation_ok": r.get("validation", {}).get("ok"),
            } for r, _ in results},
        }
        if len(results) == 2:
            a, b = results[0][0], results[1][0]
            comparison["delta_second_minus_first"] = {
                "first": a["config"], "second": b["config"],
                "false_positives_per_scan": round(
                    b["false_positives_per_scan"] - a["false_positives_per_scan"], 6),
                "lesion_sensitivity": round(
                    b["lesion_sensitivity"] - a["lesion_sensitivity"], 6),
            }
        (analysis_root / "result").mkdir(parents=True, exist_ok=True)
        (analysis_root / "result" / "comparison.json").write_text(
            json.dumps(comparison, indent=2), encoding="utf-8")
        print(f"comparison written to {analysis_root / 'result' / 'comparison.json'}")
    else:
        config = args.config or args.pred_dir.name
        out_dir = Path(args.out_dir) if args.out_dir else analysis_root / "result" / config
        official = args.official_csv if args.official_csv and Path(args.official_csv).is_file() else None
        report, summary = run_config(
            config, Path(args.pred_dir), gt_dir, scan_ids, out_dir,
            args.min_volume_ml, check_affine, official)
        print(json.dumps(summary, indent=2))
        if "validation" in report:
            print(f"validation vs official CSV: ok={report['validation']['ok']} "
                  f"(mismatches={report['validation']['n_scan_mismatches']})")


if __name__ == "__main__":
    main()