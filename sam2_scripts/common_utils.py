"""
Common utility functions shared across SAM2 tracking scripts.
"""

import os
import os.path as osp
import shutil
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
from typing import Dict, List, Tuple, Optional, Any


def load_initial_boxes(txt_path: str) -> Dict[int, Tuple[int, int, int, int]]:
    """
    Load initial bounding boxes from text file.
    Format: each line contains x, y, w, h (comma-separated)
    Returns: {obj_id: (x1, y1, x2, y2)}
    """
    prompts = {}
    with open(txt_path, 'r') as f:
        lines = f.readlines()
    for obj_id, line in enumerate(lines):
        parts = line.strip().split(',')
        if len(parts) >= 4:
            x, y, w, h = map(float, parts[:4])
            x, y, w, h = int(x), int(y), int(w), int(h)
            prompts[obj_id] = (x, y, x + w, y + h)
    return prompts


def determine_model_config(model_path: str) -> str:
    """Determine SAM2 config file based on model path."""
    if "large" in model_path.lower():
        return "configs/samurai/sam2.1_hiera_l.yaml"
    elif "base_plus" in model_path.lower() or "base+" in model_path.lower():
        return "configs/samurai/sam2.1_hiera_b+.yaml"
    elif "small" in model_path.lower():
        return "configs/samurai/sam2.1_hiera_s.yaml"
    elif "tiny" in model_path.lower():
        return "configs/samurai/sam2.1_hiera_t.yaml"
    else:
        raise ValueError(f"Unknown model size in path: {model_path}")


def prepare_frames_or_path(video_path: str) -> str:
    """Validate and return video path or frame directory."""
    if video_path.endswith(".mp4") or osp.isdir(video_path):
        return video_path
    else:
        raise ValueError("Invalid video_path format. Should be .mp4 or a directory of jpg frames.")


def mask_to_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    """Convert boolean mask to bounding box (x1, y1, x2, y2)."""
    if mask is None or not mask.any():
        return (0, 0, 0, 0)
    non_zero = np.argwhere(mask)
    if non_zero.size == 0:
        return (0, 0, 0, 0)
    y_min, x_min = non_zero.min(axis=0).tolist()
    y_max, x_max = non_zero.max(axis=0).tolist()
    return (x_min, y_min, x_max, y_max)


def mask_area(mask: Optional[np.ndarray]) -> int:
    """Calculate mask area (number of True pixels)."""
    if mask is None:
        return 0
    return int(mask.sum())


def bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """Calculate bounding box center."""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Calculate IoU between two bounding boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    ub = max(0, bx2 - bx1) * max(0, by2 - by1)
    return float(inter) / float(ua + ub - inter + 1e-6)


def normalize_bbox(bbox: Any) -> Tuple[int, int, int, int]:
    """
    Normalize various bbox formats to (x1, y1, x2, y2).
    Supports: list/tuple/ndarray/tensor with 4 elements, or dict with x1,y1,x2,y2 or x,y,w,h.
    """
    try:
        if hasattr(bbox, "detach") and callable(getattr(bbox, "detach")):
            bbox = bbox.detach().cpu().numpy()
        if isinstance(bbox, (list, tuple, np.ndarray)):
            if len(bbox) >= 4:
                x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                return (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
        if isinstance(bbox, dict):
            if all(k in bbox for k in ("x1", "y1", "x2", "y2")):
                return (int(bbox["x1"]), int(bbox["y1"]), int(bbox["x2"]), int(bbox["y2"]))
            if all(k in bbox for k in ("x", "y", "w", "h")):
                x1, y1 = float(bbox["x"]), float(bbox["y"])
                w, h = float(bbox["w"]), float(bbox["h"])
                return (int(round(x1)), int(round(y1)), int(round(x1 + w)), int(round(y1 + h)))
    except Exception:
        pass
    return (0, 0, 0, 0)


def load_all_frames(video_path: str) -> Tuple[List[np.ndarray], float, Tuple[int, int]]:
    """
    Load all frames from video or frame directory.
    Returns: (frames_list, frame_rate, (height, width))
    """
    frames = []
    frame_rate = 30.0
    
    if osp.isdir(video_path):
        files = sorted([
            osp.join(video_path, f)
            for f in os.listdir(video_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
        for p in files:
            im = cv2.imread(p)
            if im is not None:
                frames.append(im)
    else:
        cap = cv2.VideoCapture(video_path)
        frame_rate = cap.get(cv2.CAP_PROP_FPS) or 30.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
    
    if not frames:
        raise ValueError(f"No frames found in {video_path}")
    
    H, W = frames[0].shape[:2]
    return frames, frame_rate, (H, W)


def safe_symlink(src: str, dst: str) -> bool:
    """
    Create a symbolic link from src to dst.
    If symlink fails, returns False.
    """
    try:
        if osp.exists(dst) or osp.islink(dst):
            os.unlink(dst)
        os.symlink(osp.abspath(src), dst)
        return True
    except Exception:
        return False


def create_segment_frames_dir(
    loaded_frames: List[np.ndarray],
    start_idx: int,
    end_idx_exclusive: int,
    output_dir: str,
    use_symlink: bool = True
) -> str:
    """
    Create a temporary directory containing frames from start_idx to end_idx_exclusive.
    Frames are saved as 000000.jpg, 000001.jpg, etc.
    
    Args:
        loaded_frames: List of frame images (BGR format)
        start_idx: Starting frame index (inclusive)
        end_idx_exclusive: Ending frame index (exclusive)
        output_dir: Directory to create the segment frames in
        use_symlink: If True, try to use symlinks (only works if frames are already on disk)
    
    Returns:
        Path to the created directory
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for local_idx, global_idx in enumerate(range(start_idx, end_idx_exclusive)):
        if global_idx >= len(loaded_frames):
            break
        
        frame = loaded_frames[global_idx]
        frame_path = osp.join(output_dir, f"{local_idx:06d}.jpg")
        cv2.imwrite(frame_path, frame)
    
    return output_dir


class GlobalAreaMatcher:
    """
    Global area matching detector for tracking anomalies.
    Uses initial baseline areas and performs global matching to detect:
    - Area anomalies (sudden increase/decrease)
    - ID swaps (when area matches better with different ID's baseline)
    - Multiple objects merging into one bbox
    """
    
    def __init__(
        self,
        obj_ids: List[int],
        baseline_frames: int = 15,
        skip_initial_frames: int = 3,
        area_tolerance: float = 0.35,
        min_persist: int = 4,
        cooldown: int = 25,
        use_median: bool = True,
        gradual_change_threshold: float = 0.15,
        debug: bool = False
    ):
        self.obj_ids = sorted(obj_ids)
        self.baseline_frames = baseline_frames
        self.skip_initial_frames = skip_initial_frames
        self.area_tolerance = area_tolerance
        self.min_persist = min_persist
        self.cooldown = cooldown
        self.use_median = use_median
        self.gradual_change_threshold = gradual_change_threshold
        self.debug = debug
        
        self.baseline_areas: Dict[int, float] = {}
        self.area_history: Dict[int, List[float]] = {oid: [] for oid in self.obj_ids}
        self.frame_count = 0
        self.last_trigger_frame = -10**9
        self.persist_count: Dict[int, int] = {oid: 0 for oid in self.obj_ids}
        self.recent_changes: Dict[int, List[float]] = {oid: [] for oid in self.obj_ids}
        self.initialized = False
    
    def update_baseline(self, frame_idx: int, id2mask: Dict[int, np.ndarray]):
        """Update baseline areas from initial frames, skipping unstable initial frames."""
        if self.initialized:
            return
        
        current_areas = {}
        for oid in self.obj_ids:
            mask = id2mask.get(oid)
            area = mask_area(mask)
            current_areas[oid] = float(area)
            self.area_history[oid].append(area)
        
        total_frames_needed = self.baseline_frames + self.skip_initial_frames
        if frame_idx >= total_frames_needed - 1:
            for oid in self.obj_ids:
                if len(self.area_history[oid]) >= total_frames_needed:
                    baseline_data = self.area_history[oid][self.skip_initial_frames:total_frames_needed]
                    if self.use_median:
                        self.baseline_areas[oid] = float(np.median(baseline_data))
                    else:
                        self.baseline_areas[oid] = float(np.mean(baseline_data))
            self.initialized = True
            if self.debug:
                print(f"[AreaMatcher] Baseline initialized at frame {frame_idx} (skipped first {self.skip_initial_frames} frames): {self.baseline_areas}")
    
    def detect_anomaly(
        self,
        frame_idx: int,
        id2mask: Dict[int, np.ndarray]
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Detect tracking anomalies using global area matching.
        Returns: (is_anomaly, anomaly_info)
        """
        if not self.initialized:
            return False, {}
        
        if (frame_idx - self.last_trigger_frame) < self.cooldown:
            return False, {}
        
        current_areas = {}
        for oid in self.obj_ids:
            mask = id2mask.get(oid)
            area = mask_area(mask)
            current_areas[oid] = float(area)
            self.area_history[oid].append(area)
            if len(self.area_history[oid]) > 100:
                self.area_history[oid].pop(0)
            
            self.recent_changes[oid].append(area)
            if len(self.recent_changes[oid]) > 5:
                self.recent_changes[oid].pop(0)
        
        anomaly_info = {
            "frame_idx": frame_idx,
            "current_areas": current_areas.copy(),
            "baseline_areas": self.baseline_areas.copy(),
            "anomalies": []
        }
        
        triggered = False
        
        for oid in self.obj_ids:
            current_area = current_areas[oid]
            baseline_area = self.baseline_areas[oid]
            
            if baseline_area <= 0:
                continue
            
            relative_diff = abs(current_area - baseline_area) / max(baseline_area, 1.0)
            
            self_match_score = 1.0 - min(relative_diff, 1.0)
            
            best_other_match = None
            best_other_score = 0.0
            best_other_id = None
            
            for other_id in self.obj_ids:
                if other_id == oid:
                    continue
                other_baseline = self.baseline_areas[other_id]
                if other_baseline <= 0:
                    continue
                other_relative_diff = abs(current_area - other_baseline) / max(other_baseline, 1.0)
                other_match_score = 1.0 - min(other_relative_diff, 1.0)
                if other_match_score > best_other_score:
                    best_other_score = other_match_score
                    best_other_id = other_id
            
            is_anomaly = False
            anomaly_type = None
            
            if relative_diff > self.area_tolerance:
                is_gradual_change = False
                if len(self.recent_changes[oid]) >= 3:
                    recent_diffs = []
                    for i in range(1, len(self.recent_changes[oid])):
                        prev_area = self.recent_changes[oid][i-1]
                        curr_area = self.recent_changes[oid][i]
                        if prev_area > 0:
                            diff = abs(curr_area - prev_area) / max(prev_area, 1.0)
                            recent_diffs.append(diff)
                    if recent_diffs:
                        avg_recent_change = np.mean(recent_diffs)
                        if avg_recent_change < self.gradual_change_threshold:
                            is_gradual_change = True
                
                if not is_gradual_change:
                    if best_other_score > self_match_score + 0.15:
                        anomaly_type = "id_swap"
                        is_anomaly = True
                    elif current_area < baseline_area * 0.7:
                        anomaly_type = "area_drop"
                        is_anomaly = True
                    elif current_area > baseline_area * 1.4:
                        anomaly_type = "area_increase"
                        is_anomaly = True
                    elif relative_diff > self.area_tolerance * 1.5:
                        anomaly_type = "area_mismatch"
                        is_anomaly = True
            
            if is_anomaly:
                self.persist_count[oid] += 1
                if self.persist_count[oid] >= self.min_persist:
                    triggered = True
                    anomaly_info["anomalies"].append({
                        "obj_id": oid,
                        "type": anomaly_type,
                        "current_area": current_area,
                        "baseline_area": baseline_area,
                        "self_match_score": self_match_score,
                        "best_other_id": best_other_id,
                        "best_other_score": best_other_score,
                        "relative_diff": relative_diff
                    })
            else:
                self.persist_count[oid] = 0
        
        if triggered:
            self.last_trigger_frame = frame_idx
            if self.debug:
                print(f"[AreaMatcher] Anomaly detected at frame {frame_idx}: {anomaly_info['anomalies']}")
        
        return triggered, anomaly_info


def estimate_motion_priors(
    prev_results: Dict[int, Dict[str, Any]],
    obj_ids: List[int],
    restart_idx: int,
    K: int = 5
) -> Tuple[Dict[int, Tuple[float, float]], Dict[int, Tuple[float, float]], 
           Dict[int, Tuple[int, int, int, int]], Dict[int, Tuple[float, float]]]:
    """
    Estimate motion priors from previous segment results.
    Returns: (pred_centers, last_centers, last_bboxes, last_vels)
    """
    pred_centers = {}
    last_centers = {}
    last_bboxes = {}
    last_vels = {}
    
    for oid in obj_ids:
        traj = []
        for f in range(restart_idx - 1, restart_idx - 1 - K, -1):
            if f in prev_results:
                bb = prev_results[f].get("bboxes", {}).get(oid, (0, 0, 0, 0))
                if bb != (0, 0, 0, 0):
                    traj.append((f, bb))
        traj = traj[::-1]
        
        if not traj:
            continue
        
        cx2, cy2 = bbox_center(traj[-1][1])
        
        if len(traj) >= 2:
            cx1, cy1 = bbox_center(traj[-2][1])
            dt = max(1, traj[-1][0] - traj[-2][0])
            vx, vy = (cx2 - cx1) / dt, (cy2 - cy1) / dt
            px, py = cx2 + vx, cy2 + vy
        else:
            vx, vy = 0.0, 0.0
            px, py = cx2, cy2
        
        pred_centers[oid] = (px, py)
        last_centers[oid] = (cx2, cy2)
        last_bboxes[oid] = traj[-1][1]
        last_vels[oid] = (vx, vy)
    
    return pred_centers, last_centers, last_bboxes, last_vels

