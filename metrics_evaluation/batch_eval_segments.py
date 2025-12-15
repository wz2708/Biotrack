#!/usr/bin/env python3
"""
Batch evaluate per-segment tracking against per-segment keypoints, then merge results.

It reuses evaluate.py logic (including ID remapping to GT IDs) and merges all frame-object
records with continuous global_frame_id (by segment frame offset). IDs remain 1-4 (GT IDs).
"""

import argparse
import os
import os.path as osp
from pathlib import Path
import json

from evaluate import (
    load_tracking_csv,
    load_keypoints,
    evaluate_tracking,
    compute_aggregate_metrics,
    save_frame_object_results,
)


def main():
    parser = argparse.ArgumentParser(description="Batch evaluate all segments and merge results")
    parser.add_argument(
        "--results-root",
        type=str,
        default="results",
        help="Root dir containing segment_xxxx tracking CSVs",
    )
    parser.add_argument(
        "--filename-pattern",
        type=str,
        default="sam2_yolo_restart_segment_*.csv",
        help='Tracking filename pattern inside each segment folder (e.g., "basic_yolo_tracking_segment_*.csv")',
    )
    parser.add_argument(
        "--keypoints-root",
        type=str,
        default="4_fish_data",
        help="Root dir containing segment_xxxx/keypoints_segment_xxxx.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="metrics_evaluation/results_batch",
        help="Output directory for merged evaluation results",
    )
    parser.add_argument(
        "--coverage-threshold",
        type=float,
        default=0.8,
        help="Tracking correctness threshold",
    )
    parser.add_argument(
        "--remap-max-distance",
        type=float,
        default=300.0,
        help="Max distance for ID remap (tracking -> GT IDs)",
    )

    args = parser.parse_args()

    main_dir = Path(osp.dirname(osp.abspath(__file__))).parent
    results_root = main_dir / args.results_root
    keypoints_root = main_dir / args.keypoints_root
    output_dir = main_dir / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find segments present in results_root
    segments = sorted([p for p in results_root.glob("segment_*") if p.is_dir()])
    if not segments:
        print(f"No segment folders found in {results_root}")
        return

    merged_rows = []
    frame_offset = 0
    per_segment_metrics = {}

    for seg_dir in segments:
        seg_name = seg_dir.name  # segment_000X
        seg_id = seg_name.split("_")[-1]

        # tracking file
        candidates = list(seg_dir.glob(args.filename_pattern))
        if not candidates:
            print(f"[Skip] No tracking file matched in {seg_dir} with pattern {args.filename_pattern}")
            continue
        track_path = candidates[0]

        # keypoints file
        kp_path = keypoints_root / seg_name / f"keypoints_segment_{seg_id}.csv"
        if not kp_path.exists():
            print(f"[Skip] Keypoints missing: {kp_path}")
            continue

        print(f"\n== Segment {seg_id} ==")
        print(f"Tracking: {track_path}")
        print(f"Keypoints: {kp_path}")

        tracking = load_tracking_csv(str(track_path))
        keypoints = load_keypoints(str(kp_path))

        frame_object_results, _ = evaluate_tracking(
            tracking,
            keypoints,
            coverage_threshold=args.coverage_threshold,
            remap_max_distance=args.remap_max_distance,
        )

        # Shift frame ids by offset and collect rows
        for row in frame_object_results:
            row = dict(row)
            row["global_frame_id"] = row["global_frame_id"] + frame_offset
            merged_rows.append(row)

        # Update offset
        max_local_frame = max(keypoints.keys()) if keypoints else 0
        frame_offset += max_local_frame + 1

        # Per-segment metrics
        seg_metrics = compute_aggregate_metrics(frame_object_results)
        per_segment_metrics[seg_name] = seg_metrics

    # Save merged frame-object results
    merged_frame_path = output_dir / "evaluation_frame_object_merged.csv"
    save_frame_object_results(merged_rows, str(merged_frame_path))

    # Compute merged metrics
    merged_metrics = compute_aggregate_metrics(merged_rows)
    merged_metrics["per_segment"] = per_segment_metrics

    merged_summary_path = output_dir / "evaluation_summary_merged.json"
    with open(merged_summary_path, "w") as f:
        json.dump(merged_metrics, f, indent=2)

    print("\nMerged evaluation saved:")
    print(f"  Frame-object CSV: {merged_frame_path}")
    print(f"  Summary JSON    : {merged_summary_path}")


if __name__ == "__main__":
    main()

