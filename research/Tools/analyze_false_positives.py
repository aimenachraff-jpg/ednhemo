#!/usr/bin/env python3
"""Lesion-level false-positive analysis for EDNhemo.

Requires paired binary NIfTI masks with identical shape, affine and voxel grid.
A GT lesion is detected if >=1 predicted voxel overlaps it. A predicted
component is FP if it overlaps no GT component. Components use 26-connectivity.

The heatmap is in normalized voxel coordinates, NOT anatomical coordinates.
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

STRUCTURE = np.ones((3, 3, 3), dtype=bool)


def extract_components(mask, voxel_ml, min_volume_ml):
    labels, n = ndimage.label(np.asarray(mask, dtype=bool), structure=STRUCTURE)
    result = []
    for lab in range(1, n + 1):
        coords = np.argwhere(labels == lab)
        voxels = len(coords)
        volume = voxels * voxel_ml
        if volume < min_volume_ml:
            continue
        centre = coords.mean(axis=0)
        result.append({
            "id": len(result) + 1,
            "voxels": int(voxels),
            "volume_ml": float(volume),
            "x": float(centre[0]), "y": float(centre[1]), "z": float(centre[2]),
            "slice_min": int(coords[:, 2].min()),
            "slice_max": int(coords[:, 2].max()),
            "mask": labels == lab,
        })
    return result


def save_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def analyse_scan(scan_id, pred_path, gt_path, min_volume_ml):
    pred_img, gt_img = nib.load(str(pred_path)), nib.load(str(gt_path))
    pred_mask = np.asarray(pred_img.dataobj) > 0
    gt_mask = np.asarray(gt_img.dataobj) > 0
    if pred_mask.shape != gt_mask.shape:
        raise ValueError(f"{scan_id}: prediction and GT shapes differ")
    if not np.allclose(pred_img.affine, gt_img.affine, atol=1e-4):
        raise ValueError(f"{scan_id}: prediction and GT affines differ")
    spacing = tuple(float(v) for v in pred_img.header.get_zooms()[:3])
    if len(spacing) != 3 or any(v <= 0 for v in spacing):
        raise ValueError(f"{scan_id}: invalid voxel spacing {spacing}")
    voxel_ml = float(np.prod(spacing)) / 1000.0

    pred = extract_components(pred_mask, voxel_ml, min_volume_ml)
    gt = extract_components(gt_mask, voxel_ml, min_volume_ml)
    pred_labels = np.zeros(pred_mask.shape, dtype=np.int32)
    gt_labels = np.zeros(gt_mask.shape, dtype=np.int32)
    for p in pred:
        pred_labels[p["mask"]] = p["id"]
    for g in gt:
        gt_labels[g["mask"]] = g["id"]

    overlaps = np.zeros((len(gt), len(pred)), dtype=np.int64)
    valid = (gt_labels > 0) & (pred_labels > 0)
    if valid.any():
        pairs, counts = np.unique(
            np.stack((gt_labels[valid], pred_labels[valid]), axis=1),
            axis=0, return_counts=True
        )
        for (gi, pi), count in zip(pairs, counts):
            overlaps[int(gi)-1, int(pi)-1] = int(count)

    matching, false_positives = [], []
    for i, g in enumerate(gt):
        matched = np.flatnonzero(overlaps[i] > 0)
        best = int(matched[np.argmax(overlaps[i, matched])]) if len(matched) else None
        matching.append({
            "scan_id": scan_id, "gt_lesion_id": g["id"],
            "gt_volume_ml": round(g["volume_ml"], 6), "gt_voxels": g["voxels"],
            "gt_centroid_x": round(g["x"], 2), "gt_centroid_y": round(g["y"], 2),
            "gt_centroid_z": round(g["z"], 2), "detected": bool(len(matched)),
            "matched_prediction_ids": ";".join(str(j+1) for j in matched),
            "n_overlapping_predictions": len(matched),
            "overlap_voxels": int(overlaps[i].sum()),
            "best_prediction_id": best+1 if best is not None else "",
            "best_pair_overlap_voxels": int(overlaps[i, best]) if best is not None else 0,
        })

    for j, p in enumerate(pred):
        if overlaps[:, j].sum() != 0:
            continue
        false_positives.append({
            "scan_id": scan_id, "prediction_id": p["id"],
            "slice_min": p["slice_min"], "slice_max": p["slice_max"],
            "volume_ml": round(p["volume_ml"], 6), "voxels": p["voxels"],
            "confidence": "",  # binary masks do not contain probabilities
            "centroid_x": round(p["x"], 2), "centroid_y": round(p["y"], 2),
            "centroid_z": round(p["z"], 2),
            "normalized_x": p["x"] / max(pred_mask.shape[0]-1, 1),
            "normalized_y": p["y"] / max(pred_mask.shape[1]-1, 1),
            "normalized_z": p["z"] / max(pred_mask.shape[2]-1, 1),
        })

    detected = sum(r["detected"] for r in matching)
    return {
        "scan_id": scan_id, "shape": list(pred_mask.shape),
        "spacing_mm": list(spacing), "n_gt_lesions": len(gt),
        "n_predicted_components": len(pred), "n_detected_gt_lesions": detected,
        "n_missed_gt_lesions": len(gt)-detected,
        "n_false_positive_components": len(false_positives),
        "matching": matching, "false_positives": false_positives,
    }


def make_heatmap(rows, path):
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    if rows:
        h = ax.hist2d(
            [r["normalized_x"] for r in rows],
            [r["normalized_y"] for r in rows], bins=40
        )
        fig.colorbar(h[3], ax=ax, label="False-positive component count")
    else:
        ax.text(.5, .5, "No false-positive components",
                ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel="Normalized voxel X (0–1)", ylabel="Normalized voxel Y (0–1)",
           title="EDNhemo false-positive centroid heatmap")
    ax.text(.01, -.17, "Normalized voxel coordinates; not an anatomical atlas map.",
            transform=ax.transAxes, fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("false_positive_analysis"))
    parser.add_argument("--min-volume-ml", type=float, default=0.01)
    args = parser.parse_args()
    if args.min_volume_ml < 0:
        parser.error("--min-volume-ml must be >= 0")
    if not args.pred_dir.is_dir() or not args.gt_dir.is_dir():
        parser.error("--pred-dir and --gt-dir must be existing directories")

    def index(folder):
        files = {}
        for p in folder.iterdir():
            key = p.name[:-7] if p.name.endswith(".nii.gz") else (
                p.stem if p.suffix == ".nii" else None
            )
            if key is not None:
                if key in files:
                    raise ValueError(f"Duplicate scan ID {key} in {folder}")
                files[key] = p
        return files

    pred, gt = index(args.pred_dir), index(args.gt_dir)
    if set(pred) != set(gt):
        parser.error(
            f"Unpaired scan IDs. Missing GT: {sorted(set(pred)-set(gt))[:10]}; "
            f"missing predictions: {sorted(set(gt)-set(pred))[:10]}"
        )
    if not pred:
        parser.error("No paired NIfTI masks found")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    scans, all_fp, all_matching = [], [], []
    for scan_id in sorted(pred):
        result = analyse_scan(scan_id, pred[scan_id], gt[scan_id], args.min_volume_ml)
        scans.append({k: v for k, v in result.items()
                      if k not in ("matching", "false_positives")})
        all_matching.extend(result["matching"])
        all_fp.extend(result["false_positives"])

    save_csv(args.out_dir / "false_positives.csv", all_fp, [
        "scan_id", "prediction_id", "slice_min", "slice_max", "volume_ml",
        "voxels", "confidence", "centroid_x", "centroid_y", "centroid_z",
        "normalized_x", "normalized_y", "normalized_z",
    ])
    save_csv(args.out_dir / "lesion_matching.csv", all_matching, [
        "scan_id", "gt_lesion_id", "gt_volume_ml", "gt_voxels",
        "gt_centroid_x", "gt_centroid_y", "gt_centroid_z", "detected",
        "matched_prediction_ids", "n_overlapping_predictions", "overlap_voxels",
        "best_prediction_id", "best_pair_overlap_voxels",
    ])
    make_heatmap(all_fp, args.out_dir / "false_positive_heatmap.png")

    n_gt = sum(s["n_gt_lesions"] for s in scans)
    n_detected = sum(s["n_detected_gt_lesions"] for s in scans)
    n_fp = len(all_fp)
    report = {
        "title": "EDNhemo lesion-level false-positive analysis",
        "matching_rule": "GT lesion detected when >=1 predicted voxel overlaps it.",
        "false_positive_rule": "Predicted component is FP when it overlaps no GT component.",
        "connectivity": "26-connected 3D components",
        "minimum_component_volume_ml": args.min_volume_ml,
        "n_scans": len(scans), "n_ground_truth_lesions": n_gt,
        "n_detected_ground_truth_lesions": n_detected,
        "n_missed_ground_truth_lesions": n_gt-n_detected,
        "lesion_sensitivity": n_detected/n_gt if n_gt else None,
        "n_false_positive_components": n_fp,
        "false_positives_per_scan": n_fp/len(scans),
        "mean_false_positive_volume_ml": (
            float(np.mean([r["volume_ml"] for r in all_fp])) if all_fp else None
        ),
        "limitations": [
            "Paired masks must have identical shape and affine; no resampling is done.",
            "Heatmap uses normalized voxel coordinates, not anatomical regions.",
            "Confidence is blank because binary masks contain no probability map.",
            "A prediction overlapping any GT lesion is not counted as FP; split/merge "
            "relationships remain visible in lesion_matching.csv.",
            "Use the same held-out split and official evaluation protocol for comparisons.",
        ],
        "per_scan": scans,
    }
    (args.out_dir / "false_positive_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "output_dir": str(args.out_dir), "scans": len(scans),
        "GT_lesions": n_gt, "detected_GT_lesions": n_detected,
        "false_positive_components": n_fp,
        "false_positives_per_scan": n_fp/len(scans),
    }, indent=2))


if __name__ == "__main__":
    main()
