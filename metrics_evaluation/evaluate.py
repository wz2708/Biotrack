#!/usr/bin/env python3
"""
Evaluate tracking results against keypoints ground truth.

Computes tracking accuracy, keypoint coverage, and other metrics.
Records detailed intermediate values for further analysis.
"""

import argparse
import csv
import os
import os.path as osp
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from collections import defaultdict
import json

from utils.data_loader import load_keypoints, load_tracking_csv, get_bbox_center_and_area


def check_keypoint_in_bbox(
    kp: Tuple[float, float, float],  # (x, y, score)
    bbox: Tuple[int, int, int, int, float]  # (x, y, w, h, mask_area)
) -> bool:
    """
    Check if a keypoint is inside a bbox.
    
    Args:
        kp: Keypoint (x, y, score)
        bbox: Bounding box (x, y, w, h, mask_area)
        
    Returns:
        True if keypoint is inside bbox
    """
    kp_x, kp_y, kp_score = kp
    bbox_x, bbox_y, bbox_w, bbox_h, _ = bbox
    
    if np.isnan(kp_x) or np.isnan(kp_y):
        return False
    
    return (bbox_x <= kp_x <= bbox_x + bbox_w and
            bbox_y <= kp_y <= bbox_y + bbox_h)


def evaluate_frame_object(
    gt_obj_id: int,
    keypoints: List[Tuple[float, float, float]],
    tracking_bbox: Optional[Tuple[int, int, int, int, float]],
    tracking_obj_id: Optional[int],
    coverage_threshold: float = 0.5
) -> Dict:
    """
    Evaluate tracking for a single object in a single frame.
    
    Args:
        gt_obj_id: Ground truth object ID (1-4)
        keypoints: List of keypoints for this object [(x, y, score), ...]
        tracking_bbox: Tracking bbox (x, y, w, h, mask_area) or None
        tracking_obj_id: Tracking object ID or None
        coverage_threshold: Threshold for considering tracking correct (default: 0.5)
        
    Returns:
        Dictionary with evaluation results
    """
    # Filter valid keypoints (not NaN)
    valid_keypoints = [kp for kp in keypoints if not (np.isnan(kp[0]) or np.isnan(kp[1]))]
    total_kp_count = len(valid_keypoints)
    
    if total_kp_count == 0:
        return {
            'kp_total_count': 0,
            'kp_covered_count': 0,
            'kp_covered_ratio': 0.0,
            'is_tracking_correct': 0,
            'tracking_obj_id': tracking_obj_id if tracking_obj_id is not None else -1,
            'bbox_x': -1, 'bbox_y': -1, 'bbox_w': -1, 'bbox_h': -1,
            'chin_covered': 0, 'mouth_covered': 0, 'head_covered': 0,
            'middle_covered': 0, 'tail_covered': 0,
            'kp_high_conf_count': 0, 'kp_high_conf_covered': 0,
            'kp_medium_conf_count': 0, 'kp_medium_conf_covered': 0,
            'kp_low_conf_count': 0, 'kp_low_conf_covered': 0
        }
    
    # Check if tracking exists and ID matches
    if tracking_bbox is None or tracking_obj_id != gt_obj_id:
        # Tracking missing or wrong ID
        return {
            'kp_total_count': total_kp_count,
            'kp_covered_count': 0,
            'kp_covered_ratio': 0.0,
            'is_tracking_correct': 0,
            'tracking_obj_id': tracking_obj_id if tracking_obj_id is not None else -1,
            'bbox_x': -1, 'bbox_y': -1, 'bbox_w': -1, 'bbox_h': -1,
            'chin_covered': 0, 'mouth_covered': 0, 'head_covered': 0,
            'middle_covered': 0, 'tail_covered': 0,
            'kp_high_conf_count': 0, 'kp_high_conf_covered': 0,
            'kp_medium_conf_count': 0, 'kp_medium_conf_covered': 0,
            'kp_low_conf_count': 0, 'kp_low_conf_covered': 0
        }
    
    # Check each keypoint
    kp_types = ['chin', 'mouth', 'head', 'middle', 'tail']
    covered_flags = []
    covered_count = 0
    
    for i, kp in enumerate(valid_keypoints):
        in_bbox = check_keypoint_in_bbox(kp, tracking_bbox)
        covered_flags.append(1 if in_bbox else 0)
        if in_bbox:
            covered_count += 1
    
    # Per-keypoint coverage (pad to 5 if needed)
    kp_coverage = covered_flags[:5] + [0] * (5 - len(covered_flags))
    
    # Confidence-based counts
    high_conf_count = sum(1 for kp in valid_keypoints if kp[2] > 0.8)
    medium_conf_count = sum(1 for kp in valid_keypoints if 0.5 < kp[2] <= 0.8)
    low_conf_count = sum(1 for kp in valid_keypoints if kp[2] <= 0.5)
    
    high_conf_covered = sum(1 for i, kp in enumerate(valid_keypoints) 
                           if kp[2] > 0.8 and covered_flags[i] == 1)
    medium_conf_covered = sum(1 for i, kp in enumerate(valid_keypoints)
                              if 0.5 < kp[2] <= 0.8 and covered_flags[i] == 1)
    low_conf_covered = sum(1 for i, kp in enumerate(valid_keypoints)
                          if kp[2] <= 0.5 and covered_flags[i] == 1)
    
    coverage_ratio = covered_count / total_kp_count if total_kp_count > 0 else 0.0
    is_correct = 1 if coverage_ratio >= coverage_threshold else 0
    
    bbox_x, bbox_y, bbox_w, bbox_h, _ = tracking_bbox
    
    return {
        'kp_total_count': total_kp_count,
        'kp_covered_count': covered_count,
        'kp_covered_ratio': coverage_ratio,
        'is_tracking_correct': is_correct,
        'tracking_obj_id': tracking_obj_id,
        'bbox_x': bbox_x, 'bbox_y': bbox_y, 'bbox_w': bbox_w, 'bbox_h': bbox_h,
        'chin_covered': kp_coverage[0],
        'mouth_covered': kp_coverage[1],
        'head_covered': kp_coverage[2],
        'middle_covered': kp_coverage[3],
        'tail_covered': kp_coverage[4],
        'kp_high_conf_count': high_conf_count,
        'kp_high_conf_covered': high_conf_covered,
        'kp_high_conf_ratio': high_conf_covered / high_conf_count if high_conf_count > 0 else 0.0,
        'kp_medium_conf_count': medium_conf_count,
        'kp_medium_conf_covered': medium_conf_covered,
        'kp_medium_conf_ratio': medium_conf_covered / medium_conf_count if medium_conf_count > 0 else 0.0,
        'kp_low_conf_count': low_conf_count,
        'kp_low_conf_covered': low_conf_covered,
        'kp_low_conf_ratio': low_conf_covered / low_conf_count if low_conf_count > 0 else 0.0
    }


def evaluate_tracking(
    merged_tracking: Dict[int, Dict[int, Tuple[int, int, int, int, float]]],
    merged_keypoints: Dict[int, Dict[int, List[Tuple[float, float, float]]]],
    coverage_threshold: float = 0.5,
    remap_max_distance: float = 300.0
) -> Tuple[List[Dict], Dict]:
    """
    Evaluate tracking results against keypoints.
    
    Args:
        merged_tracking: {global_frame_id: {global_obj_id: (x, y, w, h, mask_area)}}
        merged_keypoints: {global_frame_id: {gt_obj_id: [(x, y, score), ...]}}
        coverage_threshold: Threshold for tracking correctness
        remap_max_distance: Max distance for remapping tracking IDs to GT IDs
        
    Returns:
        (frame_object_results, summary_stats)
    """

    def build_gt_boxes(frame_kps: Dict[int, List[Tuple[float, float, float]]]) -> Dict[int, Tuple[float, float, float, float]]:
        """
        Build GT boxes from keypoints by taking min/max of valid points.
        Returns {gt_id: (x1, y1, x2, y2)} for IDs that have at least one valid keypoint.
        """
        boxes = {}
        for gt_id, kps in frame_kps.items():
            pts = [(kp[0], kp[1]) for kp in kps if not (np.isnan(kp[0]) or np.isnan(kp[1]))]
            if not pts:
                continue
            xs, ys = zip(*pts)
            boxes[gt_id] = (min(xs), min(ys), max(xs), max(ys))
        return boxes

    def remap_tracking_ids(
        tracking_frame: Dict[int, Tuple[int, int, int, int, float]],
        gt_boxes: Dict[int, Tuple[float, float, float, float]],
        max_distance: float = 300.0
    ) -> Dict[int, Tuple[int, int, int, int, float]]:
        """
        Remap tracking IDs to GT IDs (1-4) using nearest-center matching with a distance cap.
        Returns a new dict keyed by GT IDs.
        """
        if not tracking_frame or not gt_boxes:
            return {}

        track_ids = list(tracking_frame.keys())
        gt_ids = list(gt_boxes.keys())
        assigned = {}
        used_gt = set()

        for tid in track_ids:
            x, y, w, h, _ = tracking_frame[tid]
            cx, cy = x + w / 2.0, y + h / 2.0
            best = None
            for gid in gt_ids:
                if gid in used_gt:
                    continue
                gx1, gy1, gx2, gy2 = gt_boxes[gid]
                gcx, gcy = (gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0
                dist = np.hypot(cx - gcx, cy - gcy)
                if dist <= max_distance and (best is None or dist < best[0]):
                    best = (dist, gid)
            if best is not None:
                assigned[tid] = best[1]
                used_gt.add(best[1])

        remapped = {}
        for tid, bbox in tracking_frame.items():
            gid = assigned.get(tid)
            if gid is not None:
                remapped[gid] = bbox
        return remapped

    frame_object_results = []
    summary_stats = {
        'total_frames': 0,
        'total_objects': 0,
        'total_object_frames': 0,
        'tracked_object_frames': 0,
        'correct_object_frames': 0,
        'total_keypoints': 0,
        'covered_keypoints': 0
    }
    
    # Only evaluate frames that have keypoints (use keypoints' total frames as denominator)
    all_frames = sorted(merged_keypoints.keys())
    
    for frame_id in all_frames:
        tracking_frame = merged_tracking.get(frame_id, {})
        keypoints_frame = merged_keypoints.get(frame_id, {})

        # Build GT boxes from keypoints and remap tracking IDs to GT IDs (1-4)
        gt_boxes = build_gt_boxes(keypoints_frame)
        remapped_tracking = remap_tracking_ids(
            tracking_frame,
            gt_boxes,
            max_distance=remap_max_distance
        )
        
        # Evaluate each ground truth object (1-4)
        for gt_obj_id in range(1, 5):
            keypoints = keypoints_frame.get(gt_obj_id, [])
            tracking_bbox = remapped_tracking.get(gt_obj_id)
            tracking_obj_id = gt_obj_id if tracking_bbox is not None else None
            
            result = evaluate_frame_object(
                gt_obj_id, keypoints, tracking_bbox, tracking_obj_id, coverage_threshold
            )
            
            result['global_frame_id'] = frame_id
            result['gt_obj_id'] = gt_obj_id
            frame_object_results.append(result)
            
            # Update summary stats
            summary_stats['total_object_frames'] += 1
            if tracking_bbox is not None:
                summary_stats['tracked_object_frames'] += 1
            if result['is_tracking_correct'] == 1:
                summary_stats['correct_object_frames'] += 1
            summary_stats['total_keypoints'] += result['kp_total_count']
            summary_stats['covered_keypoints'] += result['kp_covered_count']
        
        summary_stats['total_frames'] += 1
    
    summary_stats['total_objects'] = 4
    
    return frame_object_results, summary_stats


def save_frame_object_results(
    results: List[Dict],
    output_path: str
):
    """Save frame-object level results to CSV."""
    if len(results) == 0:
        return
    
    os.makedirs(osp.dirname(output_path), exist_ok=True)
    
    fieldnames = [
        'global_frame_id', 'gt_obj_id', 'tracking_obj_id',
        'kp_total_count', 'kp_covered_count', 'kp_covered_ratio',
        'chin_covered', 'mouth_covered', 'head_covered', 'middle_covered', 'tail_covered',
        'is_tracking_correct',
        'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h',
        'kp_high_conf_count', 'kp_high_conf_covered', 'kp_high_conf_ratio',
        'kp_medium_conf_count', 'kp_medium_conf_covered', 'kp_medium_conf_ratio',
        'kp_low_conf_count', 'kp_low_conf_covered', 'kp_low_conf_ratio'
    ]
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"Frame-object results saved to: {output_path}")
    print(f"  Total records: {len(results)}")


def compute_aggregate_metrics(results: List[Dict]) -> Dict:
    """Compute aggregate metrics from frame-object results."""
    if len(results) == 0:
        return {}
    
    # Overall metrics
    total_frames = len(set(r['global_frame_id'] for r in results))
    total_object_frames = len(results)
    tracked_frames = sum(1 for r in results if r['tracking_obj_id'] != -1)
    correct_frames = sum(1 for r in results if r['is_tracking_correct'] == 1)
    
    total_kp = sum(r['kp_total_count'] for r in results)
    covered_kp = sum(r['kp_covered_count'] for r in results)
    
    # Per-object metrics
    per_object_stats = defaultdict(lambda: {
        'frames_total': 0,
        'frames_tracked': 0,
        'frames_correct': 0,
        'kp_total': 0,
        'kp_covered': 0,
        'kcr_list': []
    })
    
    for r in results:
        obj_id = r['gt_obj_id']
        per_object_stats[obj_id]['frames_total'] += 1
        if r['tracking_obj_id'] != -1:
            per_object_stats[obj_id]['frames_tracked'] += 1
        if r['is_tracking_correct'] == 1:
            per_object_stats[obj_id]['frames_correct'] += 1
        per_object_stats[obj_id]['kp_total'] += r['kp_total_count']
        per_object_stats[obj_id]['kp_covered'] += r['kp_covered_count']
        if r['kp_total_count'] > 0:
            per_object_stats[obj_id]['kcr_list'].append(r['kp_covered_ratio'])
    
    # Compute per-object metrics
    per_object_metrics = {}
    for obj_id in range(1, 5):
        stats = per_object_stats[obj_id]
        if stats['frames_total'] > 0:
            per_object_metrics[obj_id] = {
                'ta': stats['frames_correct'] / stats['frames_total'],
                'kcr': stats['kp_covered'] / stats['kp_total'] if stats['kp_total'] > 0 else 0.0,
                'frames_total': stats['frames_total'],
                'frames_tracked': stats['frames_tracked'],
                'frames_correct': stats['frames_correct']
            }
    
    # Overall metrics
    metrics = {
        'tracking_accuracy': correct_frames / total_object_frames if total_object_frames > 0 else 0.0,
        'tracking_precision': correct_frames / tracked_frames if tracked_frames > 0 else 0.0,
        'tracking_recall': correct_frames / total_object_frames if total_object_frames > 0 else 0.0,
        'keypoint_coverage_rate': covered_kp / total_kp if total_kp > 0 else 0.0,
        'total_frames': total_frames,
        'total_object_frames': total_object_frames,
        'tracked_object_frames': tracked_frames,
        'correct_object_frames': correct_frames,
        'total_keypoints': total_kp,
        'covered_keypoints': covered_kp,
        'per_object': per_object_metrics
    }
    
    return metrics


def merge_keypoints_segments(keypoints_root: str) -> Dict[int, Dict[int, List[Tuple[float, float, float]]]]:
    """
    Merge keypoints from all segments into a single global structure.
    
    Supports two cases:
    1) Directory with segment subfolders: segment_*/keypoints_segment_*.csv
    2) Single CSV file containing all frames (e.g., 4_fish_raw/Data_*.csv)
    
    Args:
        keypoints_root: Root directory or file path
        
    Returns:
        {global_frame_id: {gt_obj_id: [(x, y, score), ...]}}
    """
    keypoints_path = Path(keypoints_root)
    merged_keypoints = {}
    current_frame_offset = 0
    
    if keypoints_path.is_file():
        # Single CSV file
        print(f"Loading keypoints from file: {keypoints_path}")
        merged_keypoints = load_keypoints(str(keypoints_path))
        return merged_keypoints
    
    # Directory mode: find all segment keypoints files
    segment_files = sorted(keypoints_path.glob('segment_*/keypoints_segment_*.csv'))
    
    for seg_file in segment_files:
        seg_name = seg_file.parent.name
        seg_id = int(seg_name.split('_')[-1])
        
        print(f"Loading keypoints from segment {seg_id}...")
        seg_keypoints = load_keypoints(str(seg_file))
        
        # Convert to global frame IDs
        for local_frame_id, frame_data in seg_keypoints.items():
            global_frame_id = current_frame_offset + local_frame_id
            merged_keypoints[global_frame_id] = frame_data
        
        if seg_keypoints:
            max_frame = max(seg_keypoints.keys())
            current_frame_offset += max_frame + 1
            print(f"  Loaded {len(seg_keypoints)} frames, max_frame={max_frame}")
    
    return merged_keypoints


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate tracking results against keypoints ground truth"
    )
    parser.add_argument(
        '--merged-tracking',
        type=str,
        default="/home/wz2708/samurai/results/segment_0012/original_yolo_tracking_segment_0012.csv",
        help='Path to merged tracking CSV file (from merge_segments.py)'
    )
    parser.add_argument(
        '--keypoints-root',
        type=str,
        default='/home/wz2708/samurai/4_fish_data/segment_0012/keypoints_segment_0012.csv',
        help='Root directory containing segment keypoints files, or a single CSV file'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for evaluation results (default: metrics_evaluation/results/{method_name})'
    )
    parser.add_argument(
        '--coverage-threshold',
        type=float,
        default=1.0,
        help='Threshold for considering tracking correct (default: 0.5, means >50% keypoints covered)'
    )
    
    args = parser.parse_args()
    
    # Get main directory
    script_dir = osp.dirname(osp.abspath(__file__))
    main_dir = osp.dirname(script_dir)
    os.chdir(main_dir)
    
    # Load merged tracking
    print(f"Loading merged tracking from: {args.merged_tracking}")
    merged_tracking = load_tracking_csv(args.merged_tracking)
    print(f"  Loaded {len(merged_tracking)} frames")
    
    # Merge keypoints
    keypoints_root = osp.join(main_dir, args.keypoints_root)
    print(f"\nLoading keypoints from: {keypoints_root}")
    merged_keypoints = merge_keypoints_segments(keypoints_root)
    print(f"  Loaded {len(merged_keypoints)} frames")
    
    # Evaluate
    print("\nEvaluating tracking results...")
    frame_object_results, summary_stats = evaluate_tracking(
        merged_tracking,
        merged_keypoints,
        coverage_threshold=args.coverage_threshold
    )
    
    # Compute aggregate metrics
    print("Computing aggregate metrics...")
    metrics = compute_aggregate_metrics(frame_object_results)
    if not metrics:
        print("Error: No metrics computed (empty tracking or keypoints).")
        return
    
    # Determine output directory
    if args.output_dir is None:
        method_name = Path(args.merged_tracking).stem.replace('_merged', '')
        args.output_dir = osp.join(main_dir, 'metrics_evaluation', 'results', method_name)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save results
    frame_object_path = osp.join(args.output_dir, 'evaluation_frame_object.csv')
    save_frame_object_results(frame_object_results, frame_object_path)
    
    # Save summary metrics
    metrics_path = osp.join(args.output_dir, 'evaluation_summary.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Print summary
    print("\n" + "="*60)
    print("Evaluation Summary")
    print("="*60)
    print(f"Tracking Accuracy (TA): {metrics['tracking_accuracy']:.4f}")
    print(f"Tracking Precision (TP): {metrics['tracking_precision']:.4f}")
    print(f"Tracking Recall (TR): {metrics['tracking_recall']:.4f}")
    print(f"Keypoint Coverage Rate (KCR): {metrics['keypoint_coverage_rate']:.4f}")
    print(f"\nTotal Frames: {metrics['total_frames']}")
    print(f"Total Object-Frames: {metrics['total_object_frames']}")
    print(f"Correct Object-Frames: {metrics['correct_object_frames']}")
    print(f"\nPer-Object Metrics:")
    for obj_id in sorted(metrics['per_object'].keys()):
        obj_metrics = metrics['per_object'][obj_id]
        print(f"  Object {obj_id}: TA={obj_metrics['ta']:.4f}, KCR={obj_metrics['kcr']:.4f}")
    
    print(f"\nResults saved to: {args.output_dir}")


if __name__ == '__main__':
    main()

