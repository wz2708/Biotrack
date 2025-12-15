"""
Data processing utilities for ReID training data extraction.
"""

import csv
import cv2
import numpy as np
import os.path as osp
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


def extract_fish_image_from_bbox(
    frame: np.ndarray,
    bbox: List[int],
    threshold: int = 50  # Kept for compatibility, but uses Otsu instead
) -> Optional[np.ndarray]:
    """
    Extract fish image from bbox by filtering background.
    Uses Otsu adaptive thresholding (same as occlusion data generation) for better results.
    
    Args:
        frame: Original frame (BGR format)
        bbox: Bounding box [x1, y1, x2, y2]
        threshold: Not used (kept for compatibility), uses Otsu instead
    
    Returns:
        fish_image: BGR image with background set to black, or None if invalid
    """
    x1, y1, x2, y2 = map(int, bbox)
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)
    
    if x2 <= x1 or y2 <= y1:
        return None
    
    # Extract bbox region
    bbox_region = frame[y1:y2, x1:x2].copy()
    
    # Convert to grayscale
    if len(bbox_region.shape) == 3:
        gray = cv2.cvtColor(bbox_region, cv2.COLOR_BGR2GRAY)
    else:
        gray = bbox_region
    
    # Use Otsu adaptive thresholding (same as occlusion data generation)
    crop = gray
    if crop.size == 0:
        return None
    
    # Otsu thresholding: automatically finds optimal threshold
    _, binimg = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Black pixels (value 0) are foreground (fish)
    foreground_mask = (binimg == 0)
    
    # Morphological opening to clean up the mask (same as occlusion generation)
    foreground_mask = cv2.morphologyEx(
        foreground_mask.astype(np.uint8),
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8),
        iterations=1
    ).astype(bool)
    
    # Check if we have enough foreground pixels
    foreground_ratio = foreground_mask.sum() / foreground_mask.size
    if foreground_ratio < 0.05:  # Less than 5% foreground, likely invalid
        return None
    
    # Apply mask: set background pixels to black
    fish_image = bbox_region.copy()
    fish_image[~foreground_mask] = 0  # Set background to black
    
    return fish_image


def calculate_mask_area(bbox: List[int], frame: np.ndarray, threshold: int = 50) -> float:
    """
    Calculate mask area (number of black pixels) within bbox.
    Same as YOLO data generation method.
    
    Args:
        bbox: Bounding box [x1, y1, x2, y2]
        frame: Original frame (BGR)
        threshold: Grayscale threshold for foreground
    
    Returns:
        Number of black pixels in bbox
    """
    x1, y1, x2, y2 = map(int, bbox)
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    # Extract bbox region
    bbox_region = frame[y1:y2, x1:x2]
    
    # Convert to grayscale
    if len(bbox_region.shape) == 3:
        gray = cv2.cvtColor(bbox_region, cv2.COLOR_BGR2GRAY)
    else:
        gray = bbox_region
    
    # Count black pixels (threshold < threshold)
    black_pixels = np.sum(gray < threshold)
    
    return float(black_pixels)


def validate_bbox(bbox: List[int], frame_shape: Tuple[int, int]) -> bool:
    """
    Validate bounding box is within frame bounds and has valid size.
    
    Args:
        bbox: Bounding box [x1, y1, x2, y2]
        frame_shape: Frame shape (height, width)
    
    Returns:
        True if bbox is valid
    """
    x1, y1, x2, y2 = bbox
    h, w = frame_shape[:2]
    
    # Check bounds
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return False
    
    # Check size
    if x2 <= x1 or y2 <= y1:
        return False
    
    # Check minimum size
    if (x2 - x1) < 10 or (y2 - y1) < 10:
        return False
    
    return True


def load_sam2_results(csv_path: str) -> Dict[int, List[Dict]]:
    """
    Load SAM2 tracking results from CSV file.
    
    Args:
        csv_path: Path to SAM2 CSV file
    
    Returns:
        Dictionary mapping obj_id to list of samples
        Each sample: {'frame_id': int, 'bbox': [x1,y1,x2,y2], 'mask_area': float}
    """
    samples_by_id = defaultdict(list)
    error_count = 0
    total_rows = 0
    
    if not osp.exists(csv_path):
        print(f"    ERROR: CSV file not found: {csv_path}")
        return {}
    
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        print(f"    CSV columns: {fieldnames}")
        
        for row in reader:
            total_rows += 1
            try:
                frame_id = int(row['frame_id'])
                obj_id = int(row['obj_id'])
                x, y, w, h = int(row['x']), int(row['y']), int(row['w']), int(row['h'])
                mask_area = float(row.get('mask_area', 0))
                
                # Convert to [x1, y1, x2, y2]
                bbox = [x, y, x + w, y + h]
                
                samples_by_id[obj_id].append({
                    'frame_id': frame_id,
                    'bbox': bbox,
                    'mask_area': mask_area
                })
            except (ValueError, KeyError) as e:
                error_count += 1
                if error_count <= 3:  # Only print first 3 errors
                    print(f"    Error parsing row {total_rows}: {e}")
                    print(f"      Row keys: {list(row.keys())}")
                    print(f"      Row values: {list(row.values())[:5]}...")
    
    loaded_count = sum(len(v) for v in samples_by_id.values())
    print(f"    CSV stats: Total rows={total_rows}, Errors={error_count}, Loaded={loaded_count} samples")
    
    return dict(samples_by_id)


def find_segment_annotation(
    annotation_root: str,
    segment_name: str,
    pattern: str = "sam2_*_segment_*.csv"
) -> Optional[str]:
    """
    Find annotation CSV file for a segment.
    Prefers sam2_yolo_restart (3000 frames) over sam2_pure (500 frames).
    
    Args:
        annotation_root: Root directory containing annotation CSVs
        segment_name: Segment name (e.g., "segment_0000")
        pattern: Glob pattern to match CSV files
    
    Returns:
        Path to CSV file, or None if not found
    """
    seg_dir = Path(annotation_root) / segment_name
    if not seg_dir.exists():
        return None
    
    # Replace segment name in pattern
    search_pattern = pattern.replace("segment_*", segment_name)
    csv_files = list(seg_dir.glob(search_pattern))
    
    if csv_files:
        # Prefer sam2_yolo_restart > sam2_yolo_inplace > sam2_pure > sam3
        # sam2_yolo_restart has 3000 frames (full 1 minute), sam2_pure only has 500 frames
        priority = ['restart', 'inplace', 'pure', 'sam3']
        for p in priority:
            for match in csv_files:
                if p in match.name:
                    return str(match)
        
        return str(csv_files[0])
    
    return None

