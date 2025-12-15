"""
YOLO detection and assignment utilities.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import List, Tuple, Dict, Optional, Any
from ultralytics import YOLO
try:
    from common_utils import (
        normalize_bbox, bbox_center, bbox_iou,
        estimate_motion_priors
    )
except ImportError:
    import sys
    import os.path as osp
    sys.path.insert(0, osp.dirname(__file__))
    from common_utils import (
        normalize_bbox, bbox_center, bbox_iou,
        estimate_motion_priors
    )


def yolo_detect_boxes(
    img_bgr: np.ndarray,
    model: YOLO,
    imgsz: int = 960,
    conf: float = 0.25,
    iou: float = 0.6,
    roi: Optional[Tuple[int, int, int, int]] = None
) -> List[Tuple[int, int, int, int, float]]:
    """
    Run YOLO detection on image.
    Returns: list of (x1, y1, x2, y2, confidence)
    """
    if roi is not None:
        x1, y1, x2, y2 = roi
        crop = img_bgr[y1:y2, x1:x2]
        res = model.predict(source=crop, imgsz=imgsz, conf=conf, iou=iou, verbose=False)[0]
        boxes = []
        for b in res.boxes:
            bx1, by1, bx2, by2 = map(int, b.xyxy[0].tolist())
            cf = float(b.conf[0].item())
            boxes.append((bx1 + x1, by1 + y1, bx2 + x1, by2 + y1, cf))
    else:
        res = model.predict(source=img_bgr, imgsz=imgsz, conf=conf, iou=iou, verbose=False)[0]
        boxes = []
        for b in res.boxes:
            bx1, by1, bx2, by2 = map(int, b.xyxy[0].tolist())
            cf = float(b.conf[0].item())
            boxes.append((bx1, by1, bx2, by2, cf))
    
    boxes.sort(key=lambda t: -t[4])
    return boxes


def assign_yolo_with_motion_and_order(
    obj_ids: List[int],
    det_boxes: List[Tuple[int, int, int, int, float]],
    img_diag: float,
    pred_centers: Dict[int, Tuple[float, float]],
    last_centers: Dict[int, Tuple[float, float]],
    last_bboxes: Dict[int, Tuple[int, int, int, int]],
    axis: str = "y",
    dist_w: float = 0.4,
    iou_w: float = 0.1,
    order_penalty: float = 0.6,
    last_vels: Optional[Dict[int, Tuple[float, float]]] = None,
    vel_min: float = 0.1,
    dir_penalty: float = 0.75,
    hard_dir_gate: bool = False,
    gate_dist: Optional[float] = 0.28,
    win_margin: float = 0.12,
    min_sep: int = 3,
    cross_bonus: float = 0.15
) -> Dict[int, Tuple[int, int, int, int]]:
    """
    Assign YOLO detections to object IDs using motion priors and order constraints.
    Returns: {obj_id: (x1, y1, x2, y2)}
    """
    if not obj_ids:
        return {}
    
    det_boxes_xyxy = [normalize_bbox(b[:4]) for b in det_boxes if b is not None]
    det_boxes_xyxy = [b for b in det_boxes_xyxy if (b[2] > b[0] and b[3] > b[1])]
    
    if len(det_boxes_xyxy) == 0:
        return {oid: (last_bboxes.get(oid, (0, 0, 0, 0)) or (0, 0, 0, 0)) for oid in obj_ids}
    
    det_centers = [bbox_center(b) for b in det_boxes_xyxy]
    
    def axv(c):
        return c[1] if axis == "y" else (c[0] if axis == "x" else 0.0)
    
    old_order = sorted([(oid, axv(last_centers.get(oid, (0, 0)))) for oid in obj_ids], key=lambda x: x[1])
    old_rank = {oid: i for i, (oid, _) in enumerate(old_order)}
    
    R, K = len(obj_ids), len(det_boxes_xyxy)
    use_K = min(R, K)
    det_idx = list(range(K))[:use_K]
    
    C = np.zeros((R, use_K), np.float32)
    for r, oid in enumerate(obj_ids):
        pc = pred_centers.get(oid, last_centers.get(oid, None))
        lb = last_bboxes.get(oid, None)
        v = last_vels.get(oid, (0.0, 0.0)) if (last_vels is not None) else (0.0, 0.0)
        v_axis = v[1] if axis == "y" else v[0]
        s_pred = np.sign(v_axis) if abs(v_axis) >= vel_min else 0.0
        
        for c, j in enumerate(det_idx):
            dc = det_centers[j]
            if (pc is None) or img_diag <= 0:
                d = 1.0
            else:
                d = float(np.hypot(dc[0] - pc[0], dc[1] - pc[1])) / img_diag
            
            iou_prev = bbox_iou(lb, det_boxes_xyxy[j]) if lb is not None else 0.0
            cost = dist_w * d + iou_w * (1.0 - iou_prev)
            
            if s_pred != 0.0:
                s_obs = np.sign(axv(dc) - axv(last_centers.get(oid, (0, 0))))
                if s_obs != 0.0 and (s_obs * s_pred) < 0:
                    if hard_dir_gate:
                        cost = 1e6
                    else:
                        cost += dir_penalty
            
            C[r, c] = cost
    
    if (gate_dist is not None) and (img_diag > 0):
        for r, oid in enumerate(obj_ids):
            pc = pred_centers.get(oid, last_centers.get(oid, None))
            if pc is None:
                continue
            for c, j in enumerate(det_idx):
                dc = det_centers[j]
                d = float(np.hypot(dc[0] - pc[0], dc[1] - pc[1])) / img_diag
                if d > gate_dist:
                    C[r, c] = 1e6
    
    ri, cj = linear_sum_assignment(C)
    mapping = {obj_ids[r]: det_idx[c] for r, c in zip(ri, cj)}
    row_index = {oid: r for r, oid in enumerate(obj_ids)}
    col_index = {j: c for c, j in enumerate(det_idx)}
    
    penalized = False
    if axis in ("x", "y") and len(mapping) >= 2:
        for i in range(len(obj_ids)):
            for k in range(i + 1, len(obj_ids)):
                oi, ok = obj_ids[i], obj_ids[k]
                if oi not in mapping or ok not in mapping:
                    continue
                ji, jk = mapping[oi], mapping[ok]
                vi = axv(det_centers[ji])
                vk = axv(det_centers[jk])
                ri_old, rk_old = old_rank.get(oi, 0), old_rank.get(ok, 0)
                if (ri_old < rk_old and vi > vk) or (ri_old > rk_old and vi < vk):
                    C[row_index[oi], col_index[ji]] += order_penalty
                    C[row_index[ok], col_index[jk]] += order_penalty
                    penalized = True
    if penalized:
        ri, cj = linear_sum_assignment(C)
        mapping = {obj_ids[r]: det_idx[c] for r, c in zip(ri, cj)}
    
    for oid in obj_ids:
        if oid not in mapping:
            continue
        r = row_index[oid]
        j = mapping[oid]
        c = col_index[j]
        row_costs = C[r, :]
        best = float(row_costs[c])
        second = float(sorted(row_costs)[1]) if row_costs.size > 1 else best + 999
        dv = abs(axv(det_centers[j]) - axv(last_centers.get(oid, (0, 0))))
        if (second - best) < win_margin or dv < min_sep:
            if last_bboxes.get(oid) is not None:
                ious = [(idx, bbox_iou(last_bboxes[oid], det_boxes_xyxy[idx])) for idx in det_idx]
                j_keep = max(ious, key=lambda x: x[1])[0]
                mapping[oid] = j_keep
    
    if axis in ("x", "y") and len(mapping) >= 2:
        for i in range(len(obj_ids)):
            for k in range(i + 1, len(obj_ids)):
                oi, ok = obj_ids[i], obj_ids[k]
                if oi not in mapping or ok not in mapping:
                    continue
                ji, jk = mapping[oi], mapping[ok]
                if ji not in col_index or jk not in col_index:
                    continue
                vyi = last_vels.get(oi, (0.0, 0.0))[1] if axis == "y" else last_vels.get(oi, (0.0, 0.0))[0]
                vyk = last_vels.get(ok, (0.0, 0.0))[1] if axis == "y" else last_vels.get(ok, (0.0, 0.0))[0]
                if abs(vyi) < vel_min or abs(vyk) < vel_min or vyi * vyk >= 0:
                    continue
                yi_old, yk_old = axv(last_centers.get(oi, (0, 0))), axv(last_centers.get(ok, (0, 0)))
                yi_new, yk_new = axv(det_centers[ji]), axv(det_centers[jk])
                old_sign = np.sign(yi_old - yk_old)
                new_sign = np.sign(yi_new - yk_new)
                if old_sign == 0 or new_sign == 0 or (old_sign == new_sign):
                    continue
                r_i, r_k = row_index[oi], row_index[ok]
                c_ji, c_jk = col_index[ji], col_index[jk]
                cost_keep = C[r_i, c_ji] + C[r_k, c_jk]
                cost_swap = C[r_i, c_jk] + C[r_k, c_ji] - cross_bonus
                if cost_swap < cost_keep:
                    mapping[oi], mapping[ok] = jk, ji
    
    out = {}
    for oid in obj_ids:
        j = mapping.get(oid, None)
        out[oid] = det_boxes_xyxy[j] if j is not None else (0, 0, 0, 0)
    return out


def build_init_prompts_for_restart(
    restart_idx: int,
    obj_count: int,
    loaded_frames: List[np.ndarray],
    yolo_model: YOLO,
    prev_results: Optional[Dict[int, Dict[str, Any]]],
    obj_ids: List[int],
    YOLO_IMGSZ: int = 960,
    YOLO_CONF: float = 0.25,
    YOLO_IOU: float = 0.6,
    axis: str = "y"
) -> Dict[int, Dict[str, Tuple[int, int, int, int]]]:
    """
    Build initialization prompts for restart using YOLO detection.
    Returns: {obj_id: {"box": (x1, y1, x2, y2)}}
    """
    H, W = loaded_frames[0].shape[:2]
    img_diag = float(np.hypot(H, W))
    
    img_anchor = loaded_frames[restart_idx].copy()
    yolo_boxes = yolo_detect_boxes(img_anchor, yolo_model, imgsz=YOLO_IMGSZ, conf=YOLO_CONF, iou=YOLO_IOU)
    
    if len(yolo_boxes) < len(obj_ids):
        yolo_boxes = yolo_boxes + [(0, 0, 0, 0, 0.0)] * (len(obj_ids) - len(yolo_boxes))
    else:
        yolo_boxes = yolo_boxes[:len(obj_ids)]
    
    if prev_results is not None:
        pred_centers, last_centers, last_bboxes, last_vels = estimate_motion_priors(
            prev_results, obj_ids=obj_ids, restart_idx=restart_idx, K=5
        )
    else:
        pred_centers = {oid: None for oid in obj_ids}
        last_centers = {oid: None for oid in obj_ids}
        last_bboxes = {oid: None for oid in obj_ids}
        last_vels = {oid: (0.0, 0.0) for oid in obj_ids}
    
    anchor_bboxes = assign_yolo_with_motion_and_order(
        obj_ids=obj_ids,
        det_boxes=yolo_boxes,
        img_diag=img_diag,
        pred_centers=pred_centers,
        last_centers=last_centers,
        last_bboxes=last_bboxes,
        axis=axis,
        last_vels=last_vels,
    )
    
    out = {}
    for oid in obj_ids:
        out[oid] = {"box": anchor_bboxes.get(oid, (0, 0, 0, 0))}
    return out


def match_yolo_with_previous_segment(
    start_frame_idx: int,
    loaded_frames: List[np.ndarray],
    yolo_model: YOLO,
    prev_bboxes: Dict[int, Tuple[int, int, int, int]],
    obj_ids: List[int],
    yolo_imgsz: int = 960,
    yolo_conf: float = 0.25,
    yolo_iou: float = 0.6,
    iou_threshold: float = 0.5
) -> Dict[int, Dict[str, Tuple[int, int, int, int]]]:
    """
    Match YOLO detections with previous segment's bboxes.
    If IoU is high enough, use previous segment's bbox, otherwise use YOLO's.
    
    Args:
        start_frame_idx: Frame index to start the new segment
        loaded_frames: List of all frames
        yolo_model: YOLO model for detection
        prev_bboxes: Previous segment's last frame bboxes {obj_id: (x1, y1, x2, y2)}
        obj_ids: List of object IDs
        yolo_imgsz: YOLO input image size
        yolo_conf: YOLO confidence threshold
        yolo_iou: YOLO IoU threshold
        iou_threshold: IoU threshold to decide whether to use previous bbox or YOLO bbox
    
    Returns:
        {obj_id: {"box": (x1, y1, x2, y2)}}
    """
    from common_utils import bbox_iou, bbox_center
    
    if start_frame_idx >= len(loaded_frames):
        start_frame_idx = len(loaded_frames) - 1
    
    img = loaded_frames[start_frame_idx].copy()
    yolo_detections = yolo_detect_boxes(img, yolo_model, imgsz=yolo_imgsz, conf=yolo_conf, iou=yolo_iou)
    
    if len(yolo_detections) == 0:
        out = {}
        for obj_id in obj_ids:
            if obj_id in prev_bboxes:
                out[obj_id] = {"box": prev_bboxes[obj_id]}
            else:
                out[obj_id] = {"box": (0, 0, 0, 0)}
        return out
    
    yolo_boxes = [(x1, y1, x2, y2) for x1, y1, x2, y2, _ in yolo_detections]
    
    matched = {}
    used_yolo_indices = set()
    
    for obj_id in obj_ids:
        if obj_id in prev_bboxes and prev_bboxes[obj_id] != (0, 0, 0, 0):
            prev_bbox = prev_bboxes[obj_id]
            
            best_iou = 0.0
            best_yolo_idx = None
            
            for yolo_idx, yolo_bbox in enumerate(yolo_boxes):
                if yolo_idx in used_yolo_indices:
                    continue
                iou = bbox_iou(prev_bbox, yolo_bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_yolo_idx = yolo_idx
            
            if best_iou >= iou_threshold:
                matched[obj_id] = {"box": prev_bbox}
            elif best_yolo_idx is not None:
                matched[obj_id] = {"box": yolo_boxes[best_yolo_idx]}
                used_yolo_indices.add(best_yolo_idx)
            else:
                matched[obj_id] = {"box": prev_bbox}
        else:
            matched[obj_id] = None
    
    unmatched_yolo = [i for i in range(len(yolo_boxes)) if i not in used_yolo_indices]
    unmatched_obj_ids = [oid for oid in obj_ids if matched.get(oid) is None]
    
    for obj_id, yolo_idx in zip(unmatched_obj_ids, unmatched_yolo):
        if yolo_idx < len(yolo_boxes):
            matched[obj_id] = {"box": yolo_boxes[yolo_idx]}
        else:
            matched[obj_id] = {"box": (0, 0, 0, 0)}
    
    for obj_id in obj_ids:
        if matched.get(obj_id) is None:
            matched[obj_id] = {"box": (0, 0, 0, 0)}
    
    return matched

