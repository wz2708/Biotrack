"""
Data loading utilities for keypoints and tracking results.
"""

import csv
import os.path as osp
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path


def parse_keypoints_row(row: List[str]) -> Dict[int, List[Tuple[float, float, float]]]:
    """
    Parse a row from keypoints CSV file.
    
    Keypoints CSV format:
    Frame,Time,chin_x_1,chin_y_1,chin_score_1,mouth_x_1,mouth_y_1,mouth_score_1,...
    Each object has 5 keypoints: chin, mouth, head, middle, tail
    
    Args:
        row: CSV row as list of strings
        
    Returns:
        Dictionary mapping object_id (1-4) to list of (x, y, score) tuples
    """
    if len(row) < 2:
        return {}
    
    frame_id = int(float(row[0]))  # Frame column
    
    # Keypoints for 4 objects, each with 5 keypoints (chin, mouth, head, middle, tail)
    # Format: {kp_type}_x_{obj_id}, {kp_type}_y_{obj_id}, {kp_type}_score_{obj_id}
    keypoint_types = ['chin', 'mouth', 'head', 'middle', 'tail']
    objects = {}
    
    for obj_id in range(1, 5):  # Objects 1-4
        keypoints = []
        for kp_type in keypoint_types:
            # Column indices: Frame(0), Time(1), then for each obj: chin_x, chin_y, chin_score, ...
            # Object 1: indices 2,3,4 (chin), 5,6,7 (mouth), 8,9,10 (head), 11,12,13 (middle), 14,15,16 (tail)
            # Object 2: indices 17,18,19 (chin), ...
            base_idx = 2 + (obj_id - 1) * 15  # Start index for this object
            kp_base = keypoint_types.index(kp_type) * 3  # Offset for this keypoint type
            
            x_idx = base_idx + kp_base
            y_idx = base_idx + kp_base + 1
            score_idx = base_idx + kp_base + 2
            
            if x_idx < len(row) and y_idx < len(row) and score_idx < len(row):
                try:
                    x_str = row[x_idx].strip() if x_idx < len(row) else ''
                    y_str = row[y_idx].strip() if y_idx < len(row) else ''
                    score_str = row[score_idx].strip() if score_idx < len(row) else ''
                    
                    x = float(x_str) if x_str and x_str.lower() != 'nan' else np.nan
                    y = float(y_str) if y_str and y_str.lower() != 'nan' else np.nan
                    score = float(score_str) if score_str and score_str.lower() != 'nan' else 0.0
                    
                    if not (np.isnan(x) or np.isnan(y)):
                        keypoints.append((x, y, score))
                    else:
                        keypoints.append((np.nan, np.nan, 0.0))
                except (ValueError, IndexError):
                    keypoints.append((np.nan, np.nan, 0.0))
        
        if len(keypoints) > 0:
            objects[obj_id] = keypoints
    
    return objects


def load_keypoints(keypoints_path: str) -> Dict[int, Dict[int, List[Tuple[float, float, float]]]]:
    """
    Load keypoints from CSV file.
    
    Args:
        keypoints_path: Path to keypoints CSV file
        
    Returns:
        Dictionary: {frame_id: {obj_id: [(x, y, score), ...]}}
    """
    keypoints = {}
    
    if not osp.exists(keypoints_path):
        print(f"Warning: Keypoints file not found: {keypoints_path}")
        return keypoints
    
    with open(keypoints_path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)  # Skip header
        
        for row in reader:
            if len(row) < 2:
                continue
            
            try:
                frame_id = int(float(row[0]))
                objects = parse_keypoints_row(row)
                if objects:
                    keypoints[frame_id] = objects
            except (ValueError, IndexError) as e:
                continue
    
    return keypoints


def load_tracking_csv(csv_path: str) -> Dict[int, Dict[int, Tuple[int, int, int, int, float]]]:
    """
    Load tracking results from CSV file.
    
    Supports both per-segment CSV (frame_id,obj_id,...) and merged CSV
    (global_frame_id,global_obj_id,...).
    
    Args:
        csv_path: Path to tracking CSV file.
        
    Returns:
        Dictionary: {frame_id: {obj_id: (x, y, w, h, mask_area)}}
    """
    tracking = {}
    
    if not osp.exists(csv_path):
        print(f"Warning: Tracking CSV file not found: {csv_path}")
        return tracking
    
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        
        # Determine column names
        frame_key = 'frame_id'
        obj_key = 'obj_id'
        if 'global_frame_id' in fieldnames:
            frame_key = 'global_frame_id'
        if 'global_obj_id' in fieldnames:
            obj_key = 'global_obj_id'
        
        for row in reader:
            try:
                frame_id = int(row.get(frame_key, 0))
                obj_id = int(row.get(obj_key, 0))
                x = int(float(row.get('x', 0)))
                y = int(float(row.get('y', 0)))
                w = int(float(row.get('w', 0)))
                h = int(float(row.get('h', 0)))
                mask_area = float(row.get('mask_area', 0))
                
                if frame_id not in tracking:
                    tracking[frame_id] = {}
                
                tracking[frame_id][obj_id] = (x, y, w, h, mask_area)
            except (ValueError, KeyError):
                continue
    
    return tracking


def get_bbox_center_and_area(bbox: Tuple[int, int, int, int, float]) -> Tuple[float, float, float]:
    """
    Get bbox center and area.
    
    Args:
        bbox: (x, y, w, h, mask_area)
        
    Returns:
        (center_x, center_y, area) where area is mask_area if > 0, else w*h
    """
    x, y, w, h, mask_area = bbox
    center_x = x + w / 2.0
    center_y = y + h / 2.0
    area = mask_area if mask_area > 0 else (w * h)
    return center_x, center_y, area

