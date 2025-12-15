"""
Data processing utilities for YOLO training data generation.
"""

import cv2
import csv
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


def extract_frame_by_index(video_path: str, frame_index: int) -> Optional[np.ndarray]:
    """
    Extract a specific frame from video by index.
    
    Args:
        video_path: Path to video file
        frame_index: Frame index (0-based)
    
    Returns:
        Frame as numpy array (BGR), or None if failed
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        return None
    
    return frame


def load_annotations_from_csv(csv_path: str) -> Dict[int, List[Tuple[int, int, int, int, int]]]:
    """
    Load tracking annotations from CSV file.
    
    Args:
        csv_path: Path to CSV file with format: frame_id,seg_id,obj_id,x,y,w,h,mask_area
    
    Returns:
        Dictionary mapping frame_id to list of (obj_id, x, y, w, h) tuples
    """
    annotations = defaultdict(list)
    
    try:
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    frame_id = int(row['frame_id'])
                    obj_id = int(row['obj_id'])
                    x = int(row['x'])
                    y = int(row['y'])
                    w = int(row['w'])
                    h = int(row['h'])
                    
                    annotations[frame_id].append((obj_id, x, y, w, h))
                except (ValueError, KeyError):
                    continue
    except FileNotFoundError:
        pass
    
    return dict(annotations)


def validate_bbox(x: int, y: int, w: int, h: int, img_width: int, img_height: int) -> bool:
    """
    Validate bounding box is within image bounds and has valid size.
    
    Args:
        x: Bbox left coordinate
        y: Bbox top coordinate
        w: Bbox width
        h: Bbox height
        img_width: Image width
        img_height: Image height
    
    Returns:
        True if bbox is valid
    """
    # Check bounds
    if x < 0 or y < 0 or x + w > img_width or y + h > img_height:
        return False
    
    # Check size
    if w <= 0 or h <= 0:
        return False
    
    # Check minimum size
    if w < 5 or h < 5:
        return False
    
    return True


def convert_bbox_to_yolo_format(
    x: int, y: int, w: int, h: int,
    img_width: int, img_height: int,
    class_id: int = 0
) -> Optional[str]:
    """
    Convert bounding box to YOLO format: class_id center_x center_y width height (normalized).
    
    Args:
        x: Bbox left coordinate
        y: Bbox top coordinate
        w: Bbox width
        h: Bbox height
        img_width: Image width
        img_height: Image height
        class_id: Class ID (default: 0 for fish)
    
    Returns:
        YOLO format string: "class_id cx cy nw nh", or None if invalid
    """
    # Validate bbox
    if not validate_bbox(x, y, w, h, img_width, img_height):
        return None
    
    # Calculate center and normalize
    cx = (x + w / 2.0) / img_width
    cy = (y + h / 2.0) / img_height
    nw = w / img_width
    nh = h / img_height
    
    # Ensure values are in [0, 1]
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    nw = max(0.0, min(1.0, nw))
    nh = max(0.0, min(1.0, nh))
    
    return f"{class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def find_hard_cases(
    annotations: Dict[int, List[Tuple[int, int, int, int, int]]],
    iou_threshold: float = 0.80
) -> Dict[int, bool]:
    """
    Find hard cases (frames with high IoU overlap between objects).
    
    Args:
        annotations: Dictionary mapping frame_id to list of (obj_id, x, y, w, h) tuples
        iou_threshold: IoU threshold to consider as hard case
    
    Returns:
        Dictionary mapping frame_id to True if hard case
    """
    hard_cases = {}
    
    for frame_id, bboxes in annotations.items():
        if len(bboxes) < 2:
            hard_cases[frame_id] = False
            continue
        
        # Check IoU between all pairs
        max_iou = 0.0
        for i in range(len(bboxes)):
            for j in range(i + 1, len(bboxes)):
                _, x1, y1, w1, h1 = bboxes[i]
                _, x2, y2, w2, h2 = bboxes[j]
                
                # Calculate IoU
                iou = calculate_iou(x1, y1, w1, h1, x2, y2, w2, h2)
                max_iou = max(max_iou, iou)
        
        hard_cases[frame_id] = max_iou >= iou_threshold
    
    return hard_cases


def calculate_iou(x1: int, y1: int, w1: int, h1: int,
                  x2: int, y2: int, w2: int, h2: int) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    
    Args:
        x1, y1, w1, h1: First bbox (x, y, width, height)
        x2, y2, w2, h2: Second bbox (x, y, width, height)
    
    Returns:
        IoU value [0, 1]
    """
    # Convert to (x1, y1, x2, y2) format
    box1_x1, box1_y1 = x1, y1
    box1_x2, box1_y2 = x1 + w1, y1 + h1
    box2_x1, box2_y1 = x2, y2
    box2_x2, box2_y2 = x2 + w2, y2 + h2
    
    # Calculate intersection
    inter_x1 = max(box1_x1, box2_x1)
    inter_y1 = max(box1_y1, box2_y1)
    inter_x2 = min(box1_x2, box2_x2)
    inter_y2 = min(box1_y2, box2_y2)
    
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    
    # Calculate union
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area

