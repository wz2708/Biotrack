#!/usr/bin/env python3
"""
Merge tracking results from multiple segments into a single global CSV with consistent IDs.

Uses bbox position and size (mask_area) to match IDs across segment boundaries.
"""

import argparse
import csv
import os
import os.path as osp
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np

from utils.data_loader import load_tracking_csv, get_bbox_center_and_area
from utils.id_matcher import match_segment_ids, merge_segments


def find_segment_csv_files(results_root: str, filename_pattern: str) -> List[Tuple[int, str]]:
    """
    Find all segment CSV files matching the pattern.
    
    Args:
        results_root: Root directory containing segment folders
        filename_pattern: Filename pattern (e.g., "basic_yolo_tracking_segment_*.csv")
        
    Returns:
        List of (segment_id, csv_path) tuples, sorted by segment_id
    """
    results_path = Path(results_root)
    segment_files = []
    
    # Find all segment directories
    for seg_dir in sorted(results_path.glob('segment_*')):
        if not seg_dir.is_dir():
            continue
        
        seg_name = seg_dir.name
        seg_id = int(seg_name.split('_')[-1])
        
        # Use glob to find matching CSV files in this segment directory
        # The pattern should match files like: basic_yolo_tracking_segment_0001.csv
        matching_files = list(seg_dir.glob(filename_pattern))
        
        if matching_files:
            # Use the first matching file (should be only one per segment)
            csv_file = matching_files[0]
            segment_files.append((seg_id, str(csv_file)))
            continue
        
        # Fallback: if glob didn't work, try constructing filename manually
        # Extract prefix and suffix from pattern
        if '*' in filename_pattern:
            parts = filename_pattern.split('*')
            prefix = parts[0] if len(parts) > 0 else ''
            suffix = parts[1] if len(parts) > 1 else '.csv'
            
            # Try: prefix + segment_number + suffix
            # e.g., "basic_yolo_tracking_segment_" + "0001" + ".csv"
            csv_file = seg_dir / f"{prefix}{seg_id:04d}{suffix}"
            if csv_file.exists():
                segment_files.append((seg_id, str(csv_file)))
                continue
            
            # Try: prefix + seg_name + suffix
            csv_file = seg_dir / f"{prefix}{seg_name}{suffix}"
            if csv_file.exists():
                segment_files.append((seg_id, str(csv_file)))
    
    return sorted(segment_files)


def load_all_segments(segment_files: List[Tuple[int, str]]) -> Tuple[List[Dict], List[int]]:
    """
    Load tracking data from all segments.
    
    Args:
        segment_files: List of (segment_id, csv_path) tuples
        
    Returns:
        (segment_tracking_data, segment_frame_offsets)
    """
    segment_tracking_data = []
    segment_frame_offsets = []
    current_offset = 0
    
    for seg_id, csv_path in segment_files:
        print(f"Loading segment {seg_id} from {csv_path}...")
        tracking_data = load_tracking_csv(csv_path)
        
        if tracking_data:
            max_frame = max(tracking_data.keys())
            segment_tracking_data.append(tracking_data)
            segment_frame_offsets.append(current_offset)
            current_offset += max_frame + 1
            print(f"  Loaded {len(tracking_data)} frames, max_frame={max_frame}")
        else:
            print(f"  Warning: No data loaded from segment {seg_id}")
    
    return segment_tracking_data, segment_frame_offsets


def save_merged_csv(
    merged_tracking: Dict[int, Dict[int, Tuple[int, int, int, int, float]]],
    output_path: str,
    method_name: str
):
    """
    Save merged tracking data to CSV.
    
    Args:
        merged_tracking: {global_frame_id: {global_obj_id: (x, y, w, h, mask_area)}}
        output_path: Output CSV path
        method_name: Method name for metadata
    """
    os.makedirs(osp.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['global_frame_id', 'global_obj_id', 'x', 'y', 'w', 'h', 'mask_area', 'method'])
        
        for global_frame_id in sorted(merged_tracking.keys()):
            for global_obj_id in sorted(merged_tracking[global_frame_id].keys()):
                x, y, w, h, mask_area = merged_tracking[global_frame_id][global_obj_id]
                writer.writerow([
                    global_frame_id,
                    global_obj_id,
                    x, y, w, h,
                    int(mask_area),
                    method_name
                ])
    
    print(f"Merged CSV saved to: {output_path}")
    print(f"  Total frames: {len(merged_tracking)}")
    total_objects = sum(len(frame_data) for frame_data in merged_tracking.values())
    print(f"  Total object-frame pairs: {total_objects}")


def main():
    parser = argparse.ArgumentParser(
        description="Merge tracking results from multiple segments with consistent IDs"
    )
    parser.add_argument(
        '--results-root',
        type=str,
        default='results',
        help='Root directory containing segment folders (relative to main directory)'
    )
    parser.add_argument(
        '--filename-pattern',
        type=str,
        default="basic_yolo_tracking_segment_*.csv",
        help='Filename pattern to match (e.g., "basic_yolo_tracking_segment_*.csv" or "sam2_pure_segment_*.csv")'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output merged CSV path (default: metrics_evaluation/merged/{method_name}_merged.csv)'
    )
    parser.add_argument(
        '--max-distance',
        type=float,
        default=400.0,
        help='Maximum distance for ID matching (pixels, default: 400.0)'
    )
    parser.add_argument(
        '--area-tolerance',
        type=float,
        default=0.6,
        help='Area tolerance for matching (default: 0.6, means 60% difference allowed)'
    )
    parser.add_argument(
        '--min-match-score',
        type=float,
        default=0.2,
        help='Minimum match score to consider valid (default: 0.2)'
    )
    
    args = parser.parse_args()
    
    # Get main directory
    script_dir = osp.dirname(osp.abspath(__file__))
    main_dir = osp.dirname(script_dir)
    os.chdir(main_dir)
    
    # Find all segment CSV files
    results_root = osp.join(main_dir, args.results_root)
    segment_files = find_segment_csv_files(results_root, args.filename_pattern)
    
    if len(segment_files) == 0:
        print(f"Error: No matching CSV files found with pattern: {args.filename_pattern}")
        print(f"  Searched in: {results_root}")
        return
    
    print(f"Found {len(segment_files)} segment files:")
    for seg_id, csv_path in segment_files:
        print(f"  Segment {seg_id}: {csv_path}")
    
    # Load all segments
    segment_tracking_data, segment_frame_offsets = load_all_segments(segment_files)
    
    if len(segment_tracking_data) == 0:
        print("Error: No tracking data loaded")
        return
    
    # Merge segments
    print("\nMerging segments with ID matching...")
    merged_tracking, id_mappings = merge_segments(
        segment_tracking_data,
        segment_frame_offsets,
        max_distance=args.max_distance,
        area_tolerance=args.area_tolerance,
        min_match_score=args.min_match_score
    )
    
    # Print ID mapping summary
    print("\nID Mapping Summary:")
    for seg_idx, mapping in id_mappings.items():
        print(f"  Segment {seg_idx}: {mapping}")
    
    # Determine output path
    if args.output is None:
        # Extract method name from filename pattern
        method_name = args.filename_pattern.split('_segment_')[0] if '_segment_' in args.filename_pattern else args.filename_pattern.replace('*.csv', '').replace('_', '')
        output_dir = osp.join(main_dir, 'metrics_evaluation', 'merged')
        os.makedirs(output_dir, exist_ok=True)
        args.output = osp.join(output_dir, f"{method_name}_merged.csv")
    
    # Save merged CSV
    method_name = Path(args.output).stem.replace('_merged', '')
    save_merged_csv(merged_tracking, args.output, method_name)
    
    print(f"\nMerge complete! Output: {args.output}")


if __name__ == '__main__':
    main()

