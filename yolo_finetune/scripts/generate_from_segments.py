#!/usr/bin/env python3
"""
Generate YOLO training data from segment videos and tracking results.

This script extracts frames from videos in 4_fish_data/segment_XXX/ and
pairs them with bounding box annotations from results/segment_XXX/ CSV files.
Supports multiple sampling strategies and automatic train/val split.
"""

import argparse
import os
import os.path as osp
import csv
import cv2
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from tqdm import tqdm
import glob

# Add parent directory to path for imports
import sys
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from utils.data_utils import (
    extract_frame_by_index,
    load_annotations_from_csv,
    validate_bbox,
    convert_bbox_to_yolo_format,
    find_hard_cases,
)
from utils.yolo_utils import (
    write_yolo_label,
    create_dataset_yaml,
    validate_yolo_dataset,
    get_dataset_stats,
)


def find_segment_annotations(annotation_root: str, segment_name: str,
                            pattern: str = "sam2_*_segment_*.csv") -> Optional[str]:
    """
    Find annotation CSV file for a segment.
    
    Args:
        annotation_root: Root directory containing annotation CSVs
        segment_name: Segment name (e.g., "segment_0000")
        pattern: Glob pattern to match CSV files
    
    Returns:
        Path to annotation CSV or None if not found
    """
    segment_dir = osp.join(annotation_root, segment_name)
    if not osp.exists(segment_dir):
        return None
    
    # Replace segment name in pattern
    search_pattern = pattern.replace("segment_*", segment_name)
    matches = glob.glob(osp.join(segment_dir, search_pattern))
    
    if matches:
        # Prefer sam2_yolo_restart > sam2_yolo_inplace > sam2_pure > sam3
        priority = ['restart', 'inplace', 'pure', 'sam3']
        for p in priority:
            for match in matches:
                if p in osp.basename(match):
                    return match
        
        return matches[0]
    
    return None


def sample_frames(frame_ids: List[int], strategy: str = "stride",
                 stride: int = 25, hard_cases: Optional[Set[int]] = None,
                 max_per_segment: int = 0) -> List[int]:
    """
    Sample frames based on strategy.
    
    Args:
        frame_ids: List of available frame IDs
        strategy: Sampling strategy ("stride", "hard_case", "all", "combined")
        stride: Frame stride for stride-based sampling
        hard_cases: Set of hard case frame IDs
        max_per_segment: Maximum frames per segment (0 = unlimited)
    
    Returns:
        List of selected frame IDs
    """
    if strategy == "all":
        selected = sorted(frame_ids)
    elif strategy == "stride":
        selected = sorted(frame_ids[::stride])
    elif strategy == "hard_case":
        if hard_cases is None:
            hard_cases = set()
        selected = sorted([fid for fid in frame_ids if fid in hard_cases])
    elif strategy == "combined":
        # Combine stride and hard cases
        stride_frames = sorted(frame_ids[::stride])
        if hard_cases is None:
            hard_cases = set()
        hard_frames = sorted([fid for fid in frame_ids if fid in hard_cases])
        selected = sorted(set(stride_frames) | set(hard_frames))
    else:
        raise ValueError(f"Unknown sampling strategy: {strategy}")
    
    # Apply max_per_segment limit
    if max_per_segment > 0 and len(selected) > max_per_segment:
        step = max(1, len(selected) // max_per_segment)
        selected = selected[::step]
    
    return selected


def process_segment(video_path: str, csv_path: str, output_dir: str,
                   segment_name: str, split: str, strategy: str = "stride",
                   stride: int = 25, hard_case_iou: float = 0.80,
                   max_per_segment: int = 0, min_bbox_area: int = 50,
                   check_bbox_bounds: bool = True) -> Tuple[int, int]:
    """
    Process a single segment: extract frames and generate YOLO labels.
    
    Args:
        video_path: Path to segment video
        csv_path: Path to annotation CSV
        output_dir: Output directory for YOLO dataset
        segment_name: Segment name (e.g., "segment_0000")
        split: "train" or "val"
        strategy: Sampling strategy
        stride: Frame stride
        hard_case_iou: IoU threshold for hard case detection
        max_per_segment: Maximum frames per segment
        min_bbox_area: Minimum bbox area to keep
        check_bbox_bounds: Whether to validate bbox bounds
    
    Returns:
        Tuple of (frames_processed, bboxes_written)
    """
    if not osp.exists(video_path):
        return 0, 0
    
    if not osp.exists(csv_path):
        return 0, 0
    
    # Load annotations
    annotations = load_annotations_from_csv(csv_path)
    if not annotations:
        return 0, 0
    
    # Find hard cases if needed
    hard_cases = None
    if strategy in ["hard_case", "combined"]:
        hard_cases = find_hard_cases(annotations, iou_threshold=hard_case_iou)
    
    # Sample frames
    frame_ids = sorted(annotations.keys())
    selected_frames = sample_frames(frame_ids, strategy, stride, hard_cases, max_per_segment)
    
    if not selected_frames:
        return 0, 0
    
    # Setup output directories
    img_dir = osp.join(output_dir, "images", split)
    lbl_dir = osp.join(output_dir, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    
    # Get video dimensions (read first frame)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0, 0
    
    ret, first_frame = cap.read()
    if not ret:
        cap.release()
        return 0, 0
    
    img_height, img_width = first_frame.shape[:2]
    cap.release()
    
    frames_processed = 0
    bboxes_written = 0
    
    # Process each selected frame
    for frame_idx in selected_frames:
        # Extract frame
        frame = extract_frame_by_index(video_path, frame_idx)
        if frame is None:
            continue
        
        # Get annotations for this frame
        frame_bboxes = annotations.get(frame_idx, [])
        if not frame_bboxes:
            continue
        
        # Convert bboxes to YOLO format
        yolo_bboxes = []
        for obj_id, x, y, w, h in frame_bboxes:
            # Validate bbox
            if check_bbox_bounds:
                if not validate_bbox(x, y, w, h, img_width, img_height):
                    continue
            
            # Check minimum area
            if w * h < min_bbox_area:
                continue
            
            # Convert to YOLO format
            yolo_line = convert_bbox_to_yolo_format(x, y, w, h, img_width, img_height, class_id=0)
            if yolo_line:
                yolo_bboxes.append(yolo_line)
        
        if not yolo_bboxes:
            continue
        
        # Save image and label
        img_name = f"{segment_name}_frame_{frame_idx:06d}.jpg"
        lbl_name = f"{segment_name}_frame_{frame_idx:06d}.txt"
        
        img_path = osp.join(img_dir, img_name)
        lbl_path = osp.join(lbl_dir, lbl_name)
        
        cv2.imwrite(img_path, frame)
        write_yolo_label(lbl_path, yolo_bboxes)
        
        frames_processed += 1
        bboxes_written += len(yolo_bboxes)
    
    return frames_processed, bboxes_written


def main():
    parser = argparse.ArgumentParser(
        description="Generate YOLO training data from segment videos and tracking results"
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    parser.add_argument("--video-root", type=str, default=None, help="Override video root from config")
    parser.add_argument("--annotation-root", type=str, default=None, help="Override annotation root from config")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory from config")
    parser.add_argument("--strategy", type=str, default=None, choices=["stride", "hard_case", "all", "combined"], help="Override sampling strategy")
    parser.add_argument("--stride", type=int, default=None, help="Override frame stride")
    parser.add_argument("--val-segments", type=int, default=None, help="Override number of validation segments")
    
    args = parser.parse_args()
    
    # Load config
    config_path = args.config
    if not osp.exists(config_path):
        config_path = osp.join(osp.dirname(osp.abspath(__file__)), "..", "config.yaml")
    
    if osp.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = {}
    
    # Get parameters (command line overrides config)
    video_root = args.video_root or config.get("data", {}).get("video_root", "yolo_finetune/4_fish_data")
    annotation_root = args.annotation_root or config.get("data", {}).get("annotation_root", "yolo_finetune/results")
    annotation_pattern = config.get("data", {}).get("annotation_pattern", "sam2_*_segment_*.csv")
    output_dir = args.output_dir or config.get("original_data", {}).get("output_dir", "yolo_finetune/datasets/original")
    
    sampling_config = config.get("original_data", {}).get("sampling", {})
    strategy = args.strategy or sampling_config.get("strategy", "stride")
    stride = args.stride or sampling_config.get("stride", 25)
    hard_case_iou = sampling_config.get("hard_case_iou", 0.80)
    max_per_segment = sampling_config.get("max_per_segment", 200)
    
    split_config = config.get("original_data", {}).get("split", {})
    split_method = split_config.get("method", "by_segment")
    val_segments = args.val_segments or split_config.get("val_segments", 3)
    
    validation_config = config.get("original_data", {}).get("validation", {})
    min_bbox_area = validation_config.get("min_bbox_area", 50)
    check_bbox_bounds = validation_config.get("check_bbox_bounds", True)
    
    # Find all segments
    video_root_path = Path(video_root)
    if not video_root_path.exists():
        print(f"Error: Video root directory not found: {video_root}")
        return
    
    segments = sorted([d for d in video_root_path.iterdir() 
                      if d.is_dir() and d.name.startswith("segment_")])
    
    if not segments:
        print(f"Error: No segments found in {video_root}")
        return
    
    print(f"Found {len(segments)} segments")
    print(f"Sampling strategy: {strategy}, stride: {stride}")
    
    # Determine train/val split
    if split_method == "by_segment":
        val_set = set(range(max(0, len(segments) - val_segments), len(segments)))
    else:
        val_ratio = split_config.get("val_ratio", 0.1)
        val_count = max(1, int(len(segments) * val_ratio))
        val_set = set(range(len(segments) - val_count, len(segments)))
    
    print(f"Train segments: {len(segments) - len(val_set)}, Val segments: {len(val_set)}")
    
    # Process segments
    total_frames = 0
    total_bboxes = 0
    
    for idx, segment_dir in enumerate(tqdm(segments, desc="Processing segments")):
        segment_name = segment_dir.name
        
        # Determine split
        split = "val" if idx in val_set else "train"
        
        # Find video file
        video_files = list(segment_dir.glob("segment_*.mp4"))
        if not video_files:
            continue
        
        video_path = str(video_files[0])
        
        # Find annotation CSV
        csv_path = find_segment_annotations(annotation_root, segment_name, annotation_pattern)
        if not csv_path:
            print(f"Warning: No annotation found for {segment_name}, skipping")
            continue
        
        # Process segment
        frames, bboxes = process_segment(
            video_path=video_path,
            csv_path=csv_path,
            output_dir=output_dir,
            segment_name=segment_name,
            split=split,
            strategy=strategy,
            stride=stride,
            hard_case_iou=hard_case_iou,
            max_per_segment=max_per_segment,
            min_bbox_area=min_bbox_area,
            check_bbox_bounds=check_bbox_bounds
        )
        
        total_frames += frames
        total_bboxes += bboxes
    
    # Create dataset.yaml
    yaml_path = create_dataset_yaml(output_dir)
    print(f"\nDataset YAML created: {yaml_path}")
    
    # Validate dataset
    is_valid, errors = validate_yolo_dataset(output_dir)
    if not is_valid:
        print("\nDataset validation errors:")
        for error in errors:
            print(f"  - {error}")
    else:
        print("\nDataset validation passed")
    
    # Print statistics
    stats = get_dataset_stats(output_dir)
    print(f"\nDataset statistics:")
    print(f"  Train: {stats['train']['images']} images, {stats['train']['bboxes']} bboxes")
    print(f"  Val: {stats['val']['images']} images, {stats['val']['bboxes']} bboxes")
    print(f"\nTotal processed: {total_frames} frames, {total_bboxes} bboxes")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()

