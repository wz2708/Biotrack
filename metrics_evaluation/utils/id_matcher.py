"""
ID matching utilities for maintaining consistency across segments.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import Dict, List, Tuple, Optional


def calculate_match_score(
    bbox1: Tuple[float, float, float],  # (center_x, center_y, area)
    bbox2: Tuple[float, float, float],
    max_distance: float = 200.0,
    area_tolerance: float = 0.5
) -> float:
    """
    Calculate match score between two bboxes based on position and size.
    
    Args:
        bbox1: (center_x, center_y, area) from previous segment
        bbox2: (center_x, center_y, area) from next segment
        max_distance: Maximum allowed distance (pixels)
        area_tolerance: Maximum area ratio difference (0.5 means 50% difference allowed)
        
    Returns:
        Match score (0-1, higher is better). Returns 0 if match is invalid.
    """
    cx1, cy1, area1 = bbox1
    cx2, cy2, area2 = bbox2
    
    # Distance score (normalized by max_distance)
    distance = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
    if distance > max_distance:
        return 0.0  # Too far, invalid match
    
    distance_score = 1.0 - (distance / max_distance)
    
    # Area similarity score
    if area1 > 0 and area2 > 0:
        area_ratio = min(area1, area2) / max(area1, area2)
        if area_ratio < (1.0 - area_tolerance):
            return 0.0  # Area too different, invalid match
        area_score = area_ratio
    else:
        area_score = 0.5  # Neutral if area is 0
    
    # Combined score: 60% distance + 40% area
    match_score = 0.6 * distance_score + 0.4 * area_score
    
    return match_score


def match_segment_ids(
    prev_bboxes: Dict[int, Tuple[float, float, float]],  # {local_obj_id: (cx, cy, area)}
    next_bboxes: Dict[int, Tuple[float, float, float]],
    max_distance: float = 400.0,
    area_tolerance: float = 0.6,
    min_match_score: float = 0.2
) -> Dict[int, int]:
    """
    Match object IDs between two segments using Hungarian algorithm.
    
    Args:
        prev_bboxes: Bboxes from previous segment's last frame {local_obj_id: (cx, cy, area)}
        next_bboxes: Bboxes from next segment's first frame {local_obj_id: (cx, cy, area)}
        max_distance: Maximum allowed distance for matching
        area_tolerance: Maximum area ratio difference
        min_match_score: Minimum match score to consider valid
        
    Returns:
        Mapping: {next_segment_local_obj_id: prev_segment_local_obj_id}
        If a next segment obj_id is not in the mapping, it's a new object or unmatched.
    """
    if len(prev_bboxes) == 0 or len(next_bboxes) == 0:
        return {}
    
    # Build cost matrix (we want to maximize score, so use negative)
    prev_ids = sorted(prev_bboxes.keys())
    next_ids = sorted(next_bboxes.keys())
    
    cost_matrix = np.zeros((len(prev_ids), len(next_ids)))
    
    for i, prev_id in enumerate(prev_ids):
        for j, next_id in enumerate(next_ids):
            score = calculate_match_score(
                prev_bboxes[prev_id],
                next_bboxes[next_id],
                max_distance=max_distance,
                area_tolerance=area_tolerance
            )
            # Convert to cost (negative score, higher score = lower cost)
            cost_matrix[i, j] = 1.0 - score  # Cost: 0 (perfect match) to 1.0 (no match)
    
    # Hungarian algorithm for optimal matching
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # Build mapping and filter by min_match_score
    mapping = {}
    used_prev = set()
    for i, j in zip(row_ind, col_ind):
        prev_id = prev_ids[i]
        next_id = next_ids[j]
        score = 1.0 - cost_matrix[i, j]  # Convert back to score
        
        if score >= min_match_score and prev_id not in used_prev:
            mapping[next_id] = prev_id
            used_prev.add(prev_id)

    # Second pass: try to match remaining next_ids with looser thresholds
    remaining_next = [nid for nid in next_ids if nid not in mapping]
    if remaining_next:
        loose_max_distance = max_distance * 1.5
        loose_area_tol = min(0.8, area_tolerance + 0.2)
        for next_id in remaining_next:
            best_prev = None
            best_score = 0.0
            for prev_id in prev_ids:
                if prev_id in used_prev:
                    continue
                score = calculate_match_score(
                    prev_bboxes[prev_id],
                    next_bboxes[next_id],
                    max_distance=loose_max_distance,
                    area_tolerance=loose_area_tol
                )
                if score > best_score:
                    best_score = score
                    best_prev = prev_id
            if best_prev is not None and best_score > 0:
                mapping[next_id] = best_prev
                used_prev.add(best_prev)
    
    return mapping


def merge_segments(
    segment_tracking_data: List[Dict[int, Dict[int, Tuple[int, int, int, int, float]]]],
    segment_frame_offsets: List[int],
    max_distance: float = 200.0,
    area_tolerance: float = 0.5,
    min_match_score: float = 0.3
) -> Tuple[Dict[int, Dict[int, Tuple[int, int, int, int, float]]], Dict[int, Dict[int, int]]]:
    """
    Merge multiple segments into a single global tracking result with consistent IDs.
    
    Args:
        segment_tracking_data: List of tracking data for each segment
            [{frame_id: {obj_id: (x, y, w, h, mask_area)}}, ...]
        segment_frame_offsets: List of global frame offsets for each segment
        max_distance: Maximum distance for ID matching
        area_tolerance: Area tolerance for matching
        min_match_score: Minimum match score
        
    Returns:
        (merged_tracking, id_mappings)
        - merged_tracking: {global_frame_id: {global_obj_id: (x, y, w, h, mask_area)}}
        - id_mappings: {segment_idx: {local_obj_id: global_obj_id}}
    """
    from .data_loader import get_bbox_center_and_area
    
    merged_tracking = {}
    id_mappings = {}  # {segment_idx: {local_obj_id: global_obj_id}}
    next_global_id = 1
    
    for seg_idx, tracking_data in enumerate(segment_tracking_data):
        frame_offset = segment_frame_offsets[seg_idx]
        
        if seg_idx == 0:
            # First segment: use local IDs as global IDs (assuming 1-4)
            seg_mapping = {}
            # Get all unique local IDs from first frame
            first_frame = min(tracking_data.keys()) if tracking_data else None
            if first_frame is not None:
                local_ids = sorted(tracking_data[first_frame].keys())
                for local_id in local_ids:
                    seg_mapping[local_id] = local_id  # Direct mapping for first segment
                    if local_id >= next_global_id:
                        next_global_id = local_id + 1
            id_mappings[seg_idx] = seg_mapping
        else:
            # Match with previous segment
            prev_seg_data = segment_tracking_data[seg_idx - 1]
            
            # Get last frame of previous segment
            prev_last_frame = max(prev_seg_data.keys()) if prev_seg_data else None
            prev_bboxes = {}  # {global_id: (cx, cy, area)}
            if prev_last_frame is not None:
                prev_global_mapping = id_mappings[seg_idx - 1]
                for local_id, bbox in prev_seg_data[prev_last_frame].items():
                    if local_id in prev_global_mapping:
                        global_id = prev_global_mapping[local_id]
                        cx, cy, area = get_bbox_center_and_area(bbox)
                        prev_bboxes[global_id] = (cx, cy, area)
            
            # Get first frame of current segment
            curr_first_frame = min(tracking_data.keys()) if tracking_data else None
            next_bboxes = {}  # {local_id: (cx, cy, area)}
            if curr_first_frame is not None:
                for local_id, bbox in tracking_data[curr_first_frame].items():
                    cx, cy, area = get_bbox_center_and_area(bbox)
                    next_bboxes[local_id] = (cx, cy, area)
            
            # Match: prev_global_ids -> next_local_ids
            # Create temporary mapping for matching function
            temp_prev_bboxes = {}  # {temp_id: (cx, cy, area)}
            temp_prev_to_global = {}  # {temp_id: global_id}
            temp_id = 1
            for global_id, bbox_info in prev_bboxes.items():
                temp_prev_bboxes[temp_id] = bbox_info
                temp_prev_to_global[temp_id] = global_id
                temp_id += 1
            
            # Perform matching
            match_result = match_segment_ids(
                temp_prev_bboxes,
                next_bboxes,
                max_distance=max_distance,
                area_tolerance=area_tolerance,
                min_match_score=min_match_score
            )
            
            # Build mapping: next_local_id -> global_id
            seg_mapping = {}
            for next_local_id, temp_prev_id in match_result.items():
                global_id = temp_prev_to_global[temp_prev_id]
                seg_mapping[next_local_id] = global_id
            
            # Assign new global IDs for unmatched objects
            if curr_first_frame is not None:
                for local_id in sorted(tracking_data[curr_first_frame].keys()):
                    if local_id not in seg_mapping:
                        seg_mapping[local_id] = next_global_id
                        next_global_id += 1
            
            id_mappings[seg_idx] = seg_mapping
        
        # Merge tracking data with global frame IDs and global object IDs
        for local_frame_id, frame_data in tracking_data.items():
            global_frame_id = frame_offset + local_frame_id
            
            if global_frame_id not in merged_tracking:
                merged_tracking[global_frame_id] = {}
            
            for local_obj_id, bbox in frame_data.items():
                if local_obj_id in id_mappings[seg_idx]:
                    global_obj_id = id_mappings[seg_idx][local_obj_id]
                    merged_tracking[global_frame_id][global_obj_id] = bbox
    
    return merged_tracking, id_mappings

