#!/usr/bin/env python3
"""
Merge multiple YOLO datasets into a single combined dataset.

This script combines original data and occlusion augmentation data,
optionally with weighted sampling for dataset balancing.
"""

import argparse
import os
import os.path as osp
import shutil
import yaml
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm

# Add parent directory to path for imports
import sys
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from utils.yolo_utils import create_dataset_yaml, validate_yolo_dataset, get_dataset_stats


def copy_dataset_files(source_dir: str, dest_dir: str, split: str, prefix: str = ""):
    """
    Copy dataset files from source to destination.
    
    Args:
        source_dir: Source dataset directory
        dest_dir: Destination dataset directory
        split: "train" or "val"
        prefix: Optional prefix for filenames to avoid conflicts
    """
    src_img_dir = osp.join(source_dir, "images", split)
    src_lbl_dir = osp.join(source_dir, "labels", split)
    dst_img_dir = osp.join(dest_dir, "images", split)
    dst_lbl_dir = osp.join(dest_dir, "labels", split)
    
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_lbl_dir, exist_ok=True)
    
    if not osp.exists(src_img_dir) or not osp.exists(src_lbl_dir):
        return 0, 0
    
    # Find all image files
    img_files = list(Path(src_img_dir).glob("*.jpg")) + list(Path(src_img_dir).glob("*.png"))
    
    copied_images = 0
    copied_labels = 0
    
    for img_file in img_files:
        lbl_file = Path(src_lbl_dir) / f"{img_file.stem}.txt"
        
        if not lbl_file.exists():
            continue
        
        # Add prefix if provided
        if prefix:
            dst_img_name = f"{prefix}_{img_file.name}"
            dst_lbl_name = f"{prefix}_{lbl_file.name}"
        else:
            dst_img_name = img_file.name
            dst_lbl_name = lbl_file.name
        
        dst_img_path = osp.join(dst_img_dir, dst_img_name)
        dst_lbl_path = osp.join(dst_lbl_dir, dst_lbl_name)
        
        # Check if already exists (avoid duplicates)
        if osp.exists(dst_img_path):
            continue
        
        shutil.copy2(img_file, dst_img_path)
        shutil.copy2(lbl_file, dst_lbl_path)
        
        copied_images += 1
        copied_labels += 1
    
    return copied_images, copied_labels


def merge_datasets(source_dirs: List[str], output_dir: str,
                  weights: Dict[str, float] = None, prefixes: Dict[str, str] = None):
    """
    Merge multiple YOLO datasets.
    
    Args:
        source_dirs: List of source dataset directories
        output_dir: Output directory for merged dataset
        weights: Optional weights for each source (for sampling)
        prefixes: Optional prefixes for each source (to avoid filename conflicts)
    """
    if weights is None:
        weights = {}
    if prefixes is None:
        prefixes = {}
    
    # Create output directories
    for split in ["train", "val"]:
        os.makedirs(osp.join(output_dir, "images", split), exist_ok=True)
        os.makedirs(osp.join(output_dir, "labels", split), exist_ok=True)
    
    total_stats = {"train": {"images": 0, "labels": 0}, "val": {"images": 0, "labels": 0}}
    
    # Merge each source dataset
    for source_dir in source_dirs:
        if not osp.exists(source_dir):
            print(f"Warning: Source directory not found: {source_dir}, skipping")
            continue
        
        source_name = Path(source_dir).name
        prefix = prefixes.get(source_name, "")
        
        print(f"\nMerging: {source_dir}")
        
        for split in ["train", "val"]:
            images, labels = copy_dataset_files(source_dir, output_dir, split, prefix)
            total_stats[split]["images"] += images
            total_stats[split]["labels"] += labels
            print(f"  {split}: {images} images, {labels} labels")
    
    # Create dataset.yaml
    yaml_path = create_dataset_yaml(output_dir)
    print(f"\nDataset YAML created: {yaml_path}")
    
    # Validate merged dataset
    is_valid, errors = validate_yolo_dataset(output_dir)
    if not is_valid:
        print("\nDataset validation errors:")
        for error in errors:
            print(f"  - {error}")
    else:
        print("\nDataset validation passed")
    
    # Print final statistics
    stats = get_dataset_stats(output_dir)
    print(f"\nMerged dataset statistics:")
    print(f"  Train: {stats['train']['images']} images, {stats['train']['bboxes']} bboxes")
    print(f"  Val: {stats['val']['images']} images, {stats['val']['bboxes']} bboxes")
    print(f"\nOutput directory: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Merge multiple YOLO datasets")
    parser.add_argument("--config", type=str, default="config.yaml",
                       help="Path to config file")
    parser.add_argument("--sources", type=str, nargs="+", default=None,
                       help="List of source dataset directories (overrides config)")
    parser.add_argument("--output-dir", type=str, default=None,
                       help="Override output directory from config")
    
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
    
    merge_config = config.get("merge", {})
    
    # Get source directories
    if args.sources:
        source_dirs = args.sources
    else:
        source_dirs = merge_config.get("sources", ["yolo_finetune/datasets/original", "yolo_finetune/datasets/occlusion"])
    
    output_dir = args.output_dir or merge_config.get("output_dir", "yolo_finetune/datasets/combined")
    weights = merge_config.get("weights", {})
    prefixes = {}  # Can be extended to support prefixes from config
    
    print(f"Merging {len(source_dirs)} datasets:")
    for src in source_dirs:
        print(f"  - {src}")
    print(f"Output: {output_dir}\n")
    
    merge_datasets(source_dirs, output_dir, weights, prefixes)


if __name__ == "__main__":
    main()

