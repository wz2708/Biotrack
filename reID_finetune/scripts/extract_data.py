#!/usr/bin/env python3
"""
Extract ReID training data from SAM2 tracking results.

This script extracts fish images from videos using SAM2 bbox annotations.
Uses the same background filtering method as YOLO data generation:
- Grayscale threshold < 50: foreground (fish)
- Grayscale threshold >= 50: background (set to black)
"""

import argparse
import os
import os.path as osp
import csv
import cv2
import numpy as np
import yaml
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm
from collections import defaultdict

# Add parent directory to path
import sys
reid_finetune_dir = osp.dirname(osp.dirname(osp.abspath(__file__)))
if reid_finetune_dir not in sys.path:
    sys.path.insert(0, reid_finetune_dir)

from utils.data_utils import (
    extract_fish_image_from_bbox,
    load_sam2_results,
    validate_bbox,
    calculate_mask_area,
    find_segment_annotation,
)


def extract_segment_data(
    segment_name: str,
    video_path: str,
    csv_path: str,
    output_dir: str,
    config: Dict
) -> Dict:
    """
    Extract ReID training data from a single segment.
    
    Args:
        segment_name: Segment name (e.g., "segment_0000")
        video_path: Path to video file
        csv_path: Path to SAM2 CSV result
        output_dir: Output directory
        config: Configuration dictionary
    
    Returns:
        Statistics dictionary
    """
    # Debug: Print paths
    print(f"  CSV path: {csv_path}")
    print(f"  Video path: {video_path}")
    
    # Load SAM2 results
    samples_by_id = load_sam2_results(csv_path)
    
    if len(samples_by_id) == 0:
        print(f"  Warning: No samples found in {csv_path}")
        # Check if CSV exists and show format
        if osp.exists(csv_path):
            with open(csv_path, 'r') as f:
                first_line = f.readline().strip()
                print(f"  CSV header: {first_line}")
                # Read first few data lines
                for i, line in enumerate(f):
                    if i < 3:
                        print(f"  CSV line {i+1}: {line.strip()}")
                    else:
                        break
        return {'identities': 0, 'samples': 0}
    
    # Print identity statistics
    print(f"  Loaded {len(samples_by_id)} identities from CSV")
    for obj_id, samples in samples_by_id.items():
        print(f"    Identity {obj_id}: {len(samples)} samples")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")
    
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    
    # Configuration
    threshold = config.get('background_threshold', 50)
    crop_size = tuple(config.get('crop_size', [128, 128]))
    min_mask_area = config.get('min_mask_area', 100)
    sampling_strategy = config.get('sampling_strategy', 'all')
    stride = config.get('stride', 1)
    max_samples = config.get('max_samples_per_identity', 0)
    
    # Create output directories
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    stats = {'identities': len(samples_by_id), 'samples': 0, 'skipped': 0}
    
    # Extract images for each identity
    # Use segment_name + obj_id as unique identity to avoid cross-segment ID confusion
    for obj_id, samples in samples_by_id.items():
        # Format: identity_segment_0000_0, identity_segment_0000_1, etc.
        identity_dir = output_path / f"identity_{segment_name}_{obj_id}"
        identity_dir.mkdir(exist_ok=True)
        
        # Apply sampling strategy
        if sampling_strategy == 'stride' and stride > 1:
            samples = samples[::stride]
        elif sampling_strategy == 'hard_case':
            # Keep all samples for now (hard case detection can be added later)
            pass
        
        # Limit samples per identity
        if max_samples > 0 and len(samples) > max_samples:
            # Randomly sample
            indices = np.random.choice(len(samples), max_samples, replace=False)
            samples = [samples[i] for i in indices]
        
        extracted_count = 0
        skip_reasons = defaultdict(int)  # Track skip reasons
        
        for sample in tqdm(samples, desc=f"  Identity {obj_id}", leave=False):
            frame_id = sample['frame_id']
            bbox = sample['bbox']
            mask_area = sample.get('mask_area', 0)
            
            # Skip if mask area too small
            if mask_area < min_mask_area:
                skip_reasons['mask_area_too_small'] += 1
                stats['skipped'] += 1
                if extracted_count == 0 and skip_reasons['mask_area_too_small'] <= 3:
                    print(f"      Frame {frame_id}: mask_area {mask_area} < {min_mask_area}")
                continue
            
            # Validate bbox
            if not validate_bbox(bbox, (frame_height, frame_width)):
                skip_reasons['invalid_bbox'] += 1
                stats['skipped'] += 1
                if extracted_count == 0 and skip_reasons['invalid_bbox'] <= 3:
                    print(f"      Frame {frame_id}: Invalid bbox {bbox} (frame size: {frame_width}x{frame_height})")
                continue
            
            # Seek to frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap.read()
            if not ret:
                skip_reasons['frame_read_failed'] += 1
                stats['skipped'] += 1
                if extracted_count == 0 and skip_reasons['frame_read_failed'] <= 3:
                    print(f"      Frame {frame_id}: Failed to read frame from video")
                continue
            
            # Extract fish image (filter background)
            fish_image = extract_fish_image_from_bbox(frame, bbox, threshold)
            if fish_image is None:
                skip_reasons['extract_failed'] += 1
                stats['skipped'] += 1
                if extracted_count == 0 and skip_reasons['extract_failed'] <= 3:
                    print(f"      Frame {frame_id}: extract_fish_image_from_bbox returned None (foreground ratio < 10%)")
                continue
            
            # Resize to crop_size
            fish_image = cv2.resize(fish_image, crop_size)
            
            # Save image
            output_file = identity_dir / f"frame_{frame_id:06d}.jpg"
            cv2.imwrite(str(output_file), fish_image)
            extracted_count += 1
        
        stats['samples'] += extracted_count
        
        # Print skip reasons summary for this identity
        if skip_reasons:
            print(f"    Identity {obj_id} skip reasons: {dict(skip_reasons)}")
    
    cap.release()
    
    # Print final statistics
    print(f"  Extraction complete: {stats['samples']} samples extracted, {stats['skipped']} skipped")
    
    return stats


def split_dataset(
    extracted_dir: str,
    output_dir: str,
    config: Dict
):
    """
    Split extracted data into train/val sets.
    
    Args:
        extracted_dir: Directory containing extracted images (by segment)
        output_dir: Output directory for split dataset
        config: Configuration dictionary
    """
    extracted_path = Path(extracted_dir)
    output_path = Path(output_dir)
    
    split_method = config.get('split_method', 'by_segment')
    val_segments = config.get('val_segments', 3)
    val_ratio = config.get('val_ratio', 0.1)
    
    # Find all segment directories
    segment_dirs = sorted([d for d in extracted_path.iterdir() 
                          if d.is_dir() and d.name.startswith('segment_')])
    
    if len(segment_dirs) == 0:
        # If no segment subdirectories, assume all identities are in root
        segment_dirs = [extracted_path]
    
    # Determine train/val split
    if split_method == 'by_segment':
        # Last N segments as validation
        val_segment_dirs = segment_dirs[-val_segments:] if val_segments > 0 else []
        train_segment_dirs = segment_dirs[:-val_segments] if val_segments > 0 else segment_dirs
    else:
        # By ratio: randomly assign segments
        np.random.seed(42)
        n_val = max(1, int(len(segment_dirs) * val_ratio))
        indices = np.random.permutation(len(segment_dirs))
        val_indices = set(indices[:n_val])
        train_segment_dirs = [segment_dirs[i] for i in range(len(segment_dirs)) if i not in val_indices]
        val_segment_dirs = [segment_dirs[i] for i in range(len(segment_dirs)) if i in val_indices]
    
    print(f"Train segments: {len(train_segment_dirs)}")
    print(f"Val segments: {len(val_segment_dirs)}")
    
    # Create output directories
    train_dir = output_path / "train"
    val_dir = output_path / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy/move images to train/val
    def copy_identity_images(segment_dirs, target_dir):
        identity_counter = defaultdict(int)
        
        for seg_dir in segment_dirs:
            for identity_dir in seg_dir.iterdir():
                if identity_dir.is_dir() and identity_dir.name.startswith('identity_'):
                    # Keep full identity name (e.g., "identity_segment_0000_0")
                    # This preserves segment+obj_id uniqueness
                    identity_name = identity_dir.name
                    
                    # Create target identity directory (keep full name)
                    target_identity_dir = target_dir / identity_name
                    target_identity_dir.mkdir(exist_ok=True)
                    
                    # Copy images
                    for img_file in identity_dir.glob("*.jpg"):
                        # Use frame_id in filename to avoid conflicts
                        target_file = target_identity_dir / img_file.name
                        if not target_file.exists():
                            import shutil
                            shutil.copy2(img_file, target_file)
                        identity_counter[identity_name] += 1
        
        return dict(identity_counter)
    
    print("\nCopying train images...")
    train_counts = copy_identity_images(train_segment_dirs, train_dir)
    
    print("Copying val images...")
    val_counts = copy_identity_images(val_segment_dirs, val_dir)
    
    print(f"\nTrain: {len(train_counts)} identities, {sum(train_counts.values())} samples")
    print(f"Val: {len(val_counts)} identities, {sum(val_counts.values())} samples")


def main():
    parser = argparse.ArgumentParser(
        description="Extract ReID training data from SAM2 tracking results"
    )
    parser.add_argument(
        '--config',
        type=str,
        default='reID_finetune/config.yaml',
        help='Configuration file path'
    )
    parser.add_argument(
        '--results-root',
        type=str,
        default=None,
        help='SAM2 results root directory (overrides config)'
    )
    parser.add_argument(
        '--video-root',
        type=str,
        default=None,
        help='Video files root directory (overrides config)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory (overrides config)'
    )
    parser.add_argument(
        '--segment',
        type=str,
        default=None,
        help='Process specific segment only (e.g., segment_0000)'
    )
    parser.add_argument(
        '--skip-split',
        action='store_true',
        help='Skip train/val split (only extract)'
    )
    
    args = parser.parse_args()
    
    # Get main project directory first (for config path resolution)
    script_dir = osp.dirname(osp.abspath(__file__))
    reid_finetune_dir = osp.dirname(script_dir)
    main_dir = osp.dirname(reid_finetune_dir)  # Main project directory
    
    # Load configuration
    if args.config:
        config_path = args.config
        if not osp.isabs(config_path):
            config_path = osp.join(main_dir, config_path)
    else:
        config_path = osp.join(main_dir, 'reID_finetune', 'config.yaml')
    
    if not osp.exists(config_path):
        print(f"Error: Config file not found: {config_path}")
        return
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Get main project directory (parent of reID_finetune)
    script_dir = osp.dirname(osp.abspath(__file__))
    reid_finetune_dir = osp.dirname(script_dir)
    main_dir = osp.dirname(reid_finetune_dir)  # Main project directory
    os.chdir(main_dir)  # Change to main project directory
    
    # Get paths from config or args (all relative to main directory)
    data_config = config.get('data', {})
    results_root = args.results_root or data_config.get('results_root', 'results')
    video_root = args.video_root or data_config.get('video_root', '4_fish_data')
    annotation_pattern = data_config.get('annotation_pattern', 'sam2_pure_*.csv')
    
    extraction_config = config.get('data_extraction', {})
    output_dir = args.output_dir or extraction_config.get('output_dir', 'reID_finetune/datasets/extracted')
    
    # Find segments
    results_path = Path(results_root)
    if args.segment:
        segment_dirs = [results_path / args.segment]
    else:
        segment_dirs = sorted([d for d in results_path.iterdir() 
                              if d.is_dir() and d.name.startswith('segment_')])
    
    if len(segment_dirs) == 0:
        print(f"Error: No segments found in {results_root}")
        return
    
    print(f"Found {len(segment_dirs)} segments to process")
    
    # Process each segment
    all_stats = []
    for seg_dir in segment_dirs:
        seg_name = seg_dir.name
        print(f"\nProcessing {seg_name}...")
        
        # Find CSV file
        csv_path = find_segment_annotation(results_root, seg_name, annotation_pattern)
        if not csv_path:
            print(f"  Warning: No CSV found for {seg_name}, skipping")
            continue
        
        # Find video file
        video_path = Path(video_root) / seg_name / f"{seg_name}.mp4"
        if not video_path.exists():
            print(f"  Warning: Video not found: {video_path}, skipping")
            continue
        
        # Extract data
        seg_output_dir = osp.join(output_dir, seg_name)
        stats = extract_segment_data(
            seg_name,
            str(video_path),
            csv_path,
            seg_output_dir,
            extraction_config
        )
        
        all_stats.append((seg_name, stats))
        print(f"  Extracted: {stats['samples']} samples from {stats['identities']} identities")
    
    # Print summary
    print("\n" + "="*60)
    print("Extraction Summary")
    print("="*60)
    total_samples = sum(s['samples'] for _, s in all_stats)
    total_identities = max(s['identities'] for _, s in all_stats) if all_stats else 0
    total_skipped = sum(s['skipped'] for _, s in all_stats)
    print(f"Total segments: {len(all_stats)}")
    print(f"Total identities: {total_identities}")
    print(f"Total samples: {total_samples}")
    print(f"Total skipped: {total_skipped}")
    
    # Split dataset
    if not args.skip_split:
        print("\n" + "="*60)
        print("Splitting dataset into train/val...")
        print("="*60)
        split_dataset(output_dir, output_dir, extraction_config)
        print(f"\nDataset split complete! Train/val data in: {output_dir}")


if __name__ == '__main__':
    main()

