#!/usr/bin/env python3
"""
Generate occlusion augmentation data using OcclusionMix.

This script creates synthetic training images by compositing fish from different
frames to simulate occlusion scenarios. Supports both Otsu thresholding and
SAM2-based mask extraction for better quality.
"""

import argparse
import os
import os.path as osp
import csv
import glob
import random
import math
import yaml
import numpy as np
import cv2
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

# Add parent directory to path for imports
import sys
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from utils.yolo_utils import write_yolo_label, create_dataset_yaml


USE_SAM = False
SAM_PREDICTOR = None


def build_sam2_image_predictor(sam_cfg: str, sam_ckpt: str, device: str = "cuda:0"):
    """
    Build SAM2 image predictor for better mask extraction.
    
    Args:
        sam_cfg: Path to SAM2 config file
        sam_ckpt: Path to SAM2 checkpoint
        device: Device to use
    
    Returns:
        SAM2ImagePredictor instance or None if failed
    """
    global USE_SAM, SAM_PREDICTOR
    
    try:
        import sys
        sys.path.append(osp.join(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))), "sam2"))
        from hydra import initialize, compose
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        
        with initialize(config_path=osp.dirname(sam_cfg), job_name="occmix"):
            cfg = compose(config_name=osp.basename(sam_cfg))
        
        model = build_sam2(sam_cfg, sam_ckpt, device=device)
        SAM_PREDICTOR = SAM2ImagePredictor(model)
        USE_SAM = True
        return SAM_PREDICTOR
    except Exception as e:
        print(f"Warning: SAM2 initialization failed, falling back to Otsu thresholding. Error: {e}")
        USE_SAM = False
        return None


def sam_box_to_mask(img_bgr: np.ndarray, box_xyxy: List[float], img_pred) -> np.ndarray:
    """
    Extract mask from image using SAM2.
    
    Args:
        img_bgr: Input image (BGR)
        box_xyxy: Bounding box [x1, y1, x2, y2]
        img_pred: SAM2ImagePredictor instance
    
    Returns:
        Boolean mask array
    """
    box = np.array(box_xyxy, dtype=np.float32)
    img_pred.set_image(img_bgr.copy())
    masks, _, _ = img_pred.predict(box=box[None, :], multimask_output=False)
    return masks[0].astype(bool)


def load_bboxes_csv(csv_path: str) -> Dict[int, List[Tuple[int, float, float, float, float]]]:
    """
    Load bboxes from CSV file.
    
    Expected format: frame_id, obj_id, x, y, w, h
    
    Args:
        csv_path: Path to CSV file
    
    Returns:
        Dictionary mapping frame_id to list of (obj_id, x, y, w, h) tuples
    """
    annotations = defaultdict(list)
    
    if not osp.exists(csv_path):
        return {}
    
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                fid = int(float(row["frame_id"]))
                oid = int(float(row["obj_id"]))
                x = float(row["x"])
                y = float(row["y"])
                w = float(row["w"])
                h = float(row["h"])
                annotations[fid].append((oid, x, y, w, h))
            except (KeyError, ValueError):
                continue
    
    return dict(annotations)


def bbox_xywh_to_xyxy(x: float, y: float, w: float, h: float) -> List[float]:
    """Convert bbox from (x, y, w, h) to (x1, y1, x2, y2)."""
    return [x, y, x + w, y + h]


def clip_xyxy(b: List[float], W: int, H: int) -> List[float]:
    """Clip bbox to image bounds."""
    x1, y1, x2, y2 = b
    return [max(0, x1), max(0, y1), min(W - 1, x2), min(H - 1, y2)]


def otsu_mask_from_bbox(img_gray: np.ndarray, box_xyxy: List[float]) -> np.ndarray:
    """
    Extract mask from bbox using Otsu thresholding.
    
    Args:
        img_gray: Grayscale image
        box_xyxy: Bounding box [x1, y1, x2, y2]
    
    Returns:
        Boolean mask array
    """
    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    x1 = max(0, x1)
    x2 = min(img_gray.shape[1] - 1, x2)
    y1 = max(0, y1)
    y2 = min(img_gray.shape[0] - 1, y2)
    
    crop = img_gray[y1:y2 + 1, x1:x2 + 1]
    if crop.size == 0:
        return np.zeros_like(img_gray, dtype=bool)
    
    _, binimg = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = (binimg == 0)
    
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN,
                          np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    
    mask = np.zeros_like(img_gray, dtype=bool)
    mask[y1:y2 + 1, x1:x2 + 1] = fg
    return mask


def bbox_from_mask(mask_bool: np.ndarray) -> List[float]:
    """Extract bounding box from mask."""
    ys, xs = np.where(mask_bool)
    if ys.size == 0:
        return [0, 0, 0, 0]
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def paste_with_feather(dst: np.ndarray, src: np.ndarray, mask: np.ndarray,
                       top_left: Tuple[int, int]) -> np.ndarray:
    """
    Paste source image onto destination with feathering.
    
    Args:
        dst: Destination image
        src: Source image
        mask: Boolean mask
        top_left: Top-left position (x, y)
    
    Returns:
        Modified destination image
    """
    x, y = top_left
    H, W = dst.shape[:2]
    h, w = src.shape[:2]
    x2, y2 = min(W, x + w), min(H, y + h)
    
    if x >= W or y >= H or x2 <= 0 or y2 <= 0:
        return dst
    
    sx1, sy1 = max(0, -x), max(0, -y)
    dx1, dy1 = max(0, x), max(0, y)
    ww, hh = x2 - dx1, y2 - dy1
    
    if ww <= 0 or hh <= 0:
        return dst
    
    src_roi = src[sy1:sy1 + hh, sx1:sx1 + ww]
    mask_roi = mask[sy1:sy1 + hh, sx1:sx1 + ww].astype(np.float32)
    
    k = max(3, int(0.01 * max(h, w)) // 2 * 2 + 1)
    mask_smooth = cv2.GaussianBlur(mask_roi, (k, k), 0)
    mask_smooth = np.clip(mask_smooth, 0, 1)[..., None]
    
    dst_roi = dst[dy1:dy1 + hh, dx1:dx1 + ww]
    blended = (src_roi * mask_smooth + dst_roi * (1 - mask_smooth)).astype(np.uint8)
    dst[dy1:dy1 + hh, dx1:dx1 + ww] = blended
    
    return dst


def calculate_iou_xyxy(bbox1: List[float], bbox2: List[float]) -> float:
    """Calculate IoU between two bboxes in (x1, y1, x2, y2) format."""
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    inter_x1 = max(x1_1, x1_2)
    inter_y1 = max(y1_1, y1_2)
    inter_x2 = min(x2_1, x2_2)
    inter_y2 = min(y2_1, y2_2)
    
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = area1 + area2 - inter_area + 1e-6
    
    return inter_area / union_area


def box_center_in_safe_zone(box: List[float], W: int, H: int, margin: float = 0.15) -> bool:
    """Check if box center is in safe zone (not too close to edges)."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return (margin * W <= cx <= (1 - margin) * W and
            margin * H <= cy <= (1 - margin) * H)


def mask_touches_border(mask_bool: np.ndarray) -> bool:
    """Check if mask touches image border."""
    h, w = mask_bool.shape
    return (mask_bool[0, :].any() or mask_bool[-1, :].any() or
            mask_bool[:, 0].any() or mask_bool[:, -1].any())


def darker_than_surroundings(img_gray: np.ndarray, mask_bool: np.ndarray,
                            min_delta: int = 8) -> bool:
    """Check if foreground is darker than surroundings."""
    fg = img_gray[mask_bool]
    if fg.size < 30:
        return False
    
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    ring = cv2.dilate(mask_bool.astype(np.uint8), k, iterations=1).astype(bool) & (~mask_bool)
    bg = img_gray[ring]
    
    if bg.size < 30:
        return False
    
    return (fg.mean() + min_delta) < bg.mean()


def generate_occlusion_data(video_root: str, annotation_root: str, output_dir: str,
                           per_segment: int = 120, iou_min: float = 0.25, iou_max: float = 0.65,
                           use_sam: bool = False, sam_cfg: Optional[str] = None,
                           sam_ckpt: Optional[str] = None, device: str = "cuda:0",
                           rotate_deg: float = 10.0, scale_jit: float = 0.15,
                           seed: int = 0, annotation_pattern: str = "sam2_*_segment_*.csv",
                           val_ratio: float = 0.1, split_during_generation: bool = True):
    """
    Generate occlusion augmentation data from segment videos and annotations.
    
    Args:
        video_root: Root directory with segment_XXX folders containing videos
        annotation_root: Root directory with segment_XXX folders containing CSV annotations
        output_dir: Output directory for generated data
        per_segment: Number of synthetic images per segment
        iou_min: Minimum IoU between donor and target
        iou_max: Maximum IoU between donor and target
        use_sam: Whether to use SAM2 for mask extraction
        sam_cfg: SAM2 config path
        sam_ckpt: SAM2 checkpoint path
        device: Device for SAM2
        rotate_deg: Rotation augmentation range
        scale_jit: Scale jitter range
        seed: Random seed
        annotation_pattern: Glob pattern for annotation CSV files
        val_ratio: Validation ratio for train/val split
        split_during_generation: If True, generate directly with train/val split structure
    """
    random.seed(seed)
    np.random.seed(seed)
    
    if split_during_generation:
        # Create train/val directories directly
        os.makedirs(osp.join(output_dir, "images", "train"), exist_ok=True)
        os.makedirs(osp.join(output_dir, "images", "val"), exist_ok=True)
        os.makedirs(osp.join(output_dir, "labels", "train"), exist_ok=True)
        os.makedirs(osp.join(output_dir, "labels", "val"), exist_ok=True)
    else:
        # Legacy: create flat structure
        os.makedirs(osp.join(output_dir, "images"), exist_ok=True)
        os.makedirs(osp.join(output_dir, "labels"), exist_ok=True)
    
    # Find all segment directories
    segments = []
    for p in sorted(glob.glob(osp.join(video_root, "segment_*"))):
        if osp.isdir(p):
            segments.append(p)
    
    if not segments:
        print(f"Error: No segment_XXX directories found in {video_root}")
        return
    
    # Load data from all segments
    M = []
    for seg_dir in segments:
        segment_name = Path(seg_dir).name
        
        # Find video file
        video_files = list(Path(seg_dir).glob("segment_*.mp4"))
        if not video_files:
            continue
        
        video_path = str(video_files[0])
        
        # Find annotation CSV
        annotation_dir = osp.join(annotation_root, segment_name)
        if not osp.exists(annotation_dir):
            continue
        
        search_pattern = annotation_pattern.replace("segment_*", segment_name)
        csv_files = glob.glob(osp.join(annotation_dir, search_pattern))
        if not csv_files:
            continue
        
        # Prefer sam2_yolo_restart > sam2_yolo_inplace > sam2_pure > sam3
        csv_path = None
        priority = ['restart', 'inplace', 'pure', 'sam3']
        for p in priority:
            for match in csv_files:
                if p in osp.basename(match):
                    csv_path = match
                    break
            if csv_path:
                break
        
        if not csv_path:
            csv_path = csv_files[0]
        
        bbox_map = load_bboxes_csv(csv_path)
        if not bbox_map:
            continue
        
        M.append((seg_dir, video_path, bbox_map, segment_name))
    
    if not M:
        print("Error: No valid data found")
        return
    
    # Initialize SAM if requested
    img_pred = None
    if use_sam and sam_cfg and sam_ckpt:
        img_pred = build_sam2_image_predictor(sam_cfg, sam_ckpt, device)
    
    # Import frame extraction utility
    from utils.data_utils import extract_frame_by_index
    
    # Generate synthetic images
    total = 0
    for seg_dir, video_t, bbox_t, seg_name_t in tqdm(M, desc="Processing segments"):
        # Select donor from different segment for diversity
        donor_m = random.choice([x for x in M if x[0] != seg_dir] or [(seg_dir, video_t, bbox_t, seg_name_t)])
        video_d, bbox_d, seg_name_d = donor_m[1], donor_m[2], donor_m[3]
        
        made = 0
        tries = 0
        max_tries = per_segment * 15
        
        while made < per_segment and tries < max_tries:
            tries += 1
            
            # Select target frame
            if not bbox_t:
                break
            
            fid_t = random.choice(list(bbox_t.keys()))
            boxes_t = bbox_t[fid_t]
            if not boxes_t:
                continue
            
            # Extract target frame from video
            img_t = extract_frame_by_index(video_t, fid_t)
            if img_t is None:
                continue
            
            H, W = img_t.shape[:2]
            img_t_gray = cv2.cvtColor(img_t, cv2.COLOR_BGR2GRAY)
            
            # Select target fish
            oid_t, x, y, w, h = random.choice(boxes_t)
            box_t = bbox_xywh_to_xyxy(x, y, w, h)
            box_t = clip_xyxy(box_t, W, H)
            
            # Select donor frame and fish
            if not bbox_d:
                continue
            
            fid_d = random.choice(list(bbox_d.keys()))
            boxes_d = bbox_d[fid_d]
            if not boxes_d:
                continue
            
            oid_d, x2, y2, w2, h2 = random.choice(boxes_d)
            
            # Extract donor frame from video
            img_d = extract_frame_by_index(video_d, fid_d)
            if img_d is None:
                continue
            
            Hd, Wd = img_d.shape[:2]
            box_d = bbox_xywh_to_xyxy(x2, y2, w2, h2)
            box_d = clip_xyxy(box_d, Wd, Hd)
            
            # Extract donor mask
            if USE_SAM and img_pred is not None:
                donor_mask = sam_box_to_mask(img_d, box_d, img_pred)
            else:
                donor_mask = otsu_mask_from_bbox(cv2.cvtColor(img_d, cv2.COLOR_BGR2GRAY), box_d)
            
            # Quality checks
            if not box_center_in_safe_zone(box_d, Wd, Hd, margin=0.15):
                continue
            
            if donor_mask.sum() < 50:
                continue
            
            img_d_gray = cv2.cvtColor(img_d, cv2.COLOR_BGR2GRAY)
            if not darker_than_surroundings(img_d_gray, donor_mask, min_delta=8):
                continue
            
            if mask_touches_border(donor_mask):
                continue
            
            # Extract donor patch
            bx = bbox_from_mask(donor_mask)
            if bx[2] - bx[0] < 5 or bx[3] - bx[1] < 5:
                continue
            
            x1, y1, x2, y2 = [int(v) for v in bx]
            patch = img_d[y1:y2 + 1, x1:x2 + 1].copy()
            mask = donor_mask[y1:y2 + 1, x1:x2 + 1].astype(np.uint8)
            
            # Apply augmentation
            ang = random.uniform(-rotate_deg, rotate_deg)
            sca = 1.0 + random.uniform(-scale_jit, scale_jit)
            Mrot = cv2.getRotationMatrix2D(((patch.shape[1] - 1) / 2.0, (patch.shape[0] - 1) / 2.0), ang, sca)
            ph, pw = patch.shape[:2]
            patch = cv2.warpAffine(patch, Mrot, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            mask = cv2.warpAffine(mask, Mrot, (pw, ph), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
            
            if mask.sum() < 50:
                continue
            
            # Find placement position
            cx = (box_t[0] + box_t[2]) // 2
            cy = (box_t[1] + box_t[3]) // 2
            ok_place = False
            box_d_new = None
            top_left = None
            
            for _ in range(40):
                dx = int(random.uniform(-0.40, 0.40) * max(1, box_t[2] - box_t[0]))
                dy = int(random.uniform(-0.40, 0.40) * max(1, box_t[3] - box_t[1]))
                candidate_top_left = (int(cx - patch.shape[1] // 2 + dx), int(cy - patch.shape[0] // 2 + dy))
                
                # Project mask to canvas
                x0, y0 = candidate_top_left
                mask_proj = np.zeros((H, W), dtype=np.uint8)
                
                dx1 = max(0, x0)
                dy1 = max(0, y0)
                dx2 = min(W, x0 + mask.shape[1])
                dy2 = min(H, y0 + mask.shape[0])
                
                if dx2 <= dx1 or dy2 <= dy1:
                    continue
                
                sx1 = max(0, -x0)
                sy1 = max(0, -y0)
                sw = dx2 - dx1
                sh = dy2 - dy1
                
                mask_proj[dy1:dy2, dx1:dx2] = np.maximum(
                    mask_proj[dy1:dy2, dx1:dx2],
                    (mask[sy1:sy1 + sh, sx1:sx1 + sw] > 0).astype(np.uint8)
                )
                
                m_bool = mask_proj.astype(bool)
                candidate_box_d = bbox_from_mask(m_bool)
                
                if candidate_box_d[2] - candidate_box_d[0] < 5 or candidate_box_d[3] - candidate_box_d[1] < 5:
                    continue
                
                # Check IoU with target fish
                ov = calculate_iou_xyxy(candidate_box_d, box_t)
                if iou_min <= ov <= iou_max:
                    # Also check IoU with other original fish to avoid high overlap
                    max_overlap_with_others = 0.0
                    for _oid2, _x2, _y2, _w2, _h2 in boxes_t:
                        if _oid2 == oid_t:  # Skip target fish (we want overlap with it)
                            continue
                        other_box = bbox_xywh_to_xyxy(_x2, _y2, _w2, _h2)
                        other_box = clip_xyxy(other_box, W, H)
                        overlap = calculate_iou_xyxy(candidate_box_d, other_box)
                        max_overlap_with_others = max(max_overlap_with_others, overlap)
                    
                    # Accept if overlap with other fish is reasonable (< 0.85)
                    if max_overlap_with_others < 0.85:
                        ok_place = True
                        box_d_new = candidate_box_d
                        top_left = candidate_top_left
                        break
            
            if not ok_place or box_d_new is None or top_left is None:
                continue
            
            # Paste donor onto target
            img_mix = img_t.copy()
            paste_with_feather(img_mix, patch, (mask > 0).astype(np.uint8), top_left)
            
            # Generate YOLO labels
            out_name = f"occmix_{seg_name_t}_{fid_t:06d}_{seg_name_d}_{fid_d:06d}_{made:04d}"
            
            # Determine split (train/val) during generation
            if split_during_generation:
                # Use random assignment for train/val split
                is_val = random.random() < val_ratio
                split = "val" if is_val else "train"
                out_img = osp.join(output_dir, "images", split, out_name + ".jpg")
                out_lbl = osp.join(output_dir, "labels", split, out_name + ".txt")
            else:
                # Legacy: flat structure
                out_img = osp.join(output_dir, "images", out_name + ".jpg")
                out_lbl = osp.join(output_dir, "labels", out_name + ".txt")
            
            cv2.imwrite(out_img, img_mix)
            
            # Write labels: all original fish + donor
            # Filter out any original fish that overlap too much with donor (IoU > 0.85)
            yolo_labels = []
            
            # Original fish (filter high overlap with donor)
            for _oid, _x, _y, _w, _h in boxes_t:
                orig_box = bbox_xywh_to_xyxy(_x, _y, _w, _h)
                orig_box = clip_xyxy(orig_box, W, H)
                
                # Skip if overlaps too much with donor
                overlap_iou = calculate_iou_xyxy(orig_box, box_d_new)
                if overlap_iou > 0.85:
                    continue  # Skip this original fish to avoid duplicate
                
                if orig_box[2] - orig_box[0] > 2 and orig_box[3] - orig_box[1] > 2:
                    cx = (orig_box[0] + orig_box[2]) / 2.0 / W
                    cy = (orig_box[1] + orig_box[3]) / 2.0 / H
                    nw = (orig_box[2] - orig_box[0]) / W
                    nh = (orig_box[3] - orig_box[1]) / H
                    yolo_labels.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            
            # Donor fish
            donor_box = clip_xyxy(box_d_new, W, H)
            if donor_box[2] - donor_box[0] > 2 and donor_box[3] - donor_box[1] > 2:
                cx = (donor_box[0] + donor_box[2]) / 2.0 / W
                cy = (donor_box[1] + donor_box[3]) / 2.0 / H
                nw = (donor_box[2] - donor_box[0]) / W
                nh = (donor_box[3] - donor_box[1]) / H
                yolo_labels.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            
            # Only save if we have at least one label (donor + at least one original)
            if len(yolo_labels) >= 2:
                with open(out_lbl, "w") as f:
                    for label in yolo_labels:
                        f.write(label + "\n")
            else:
                # Not enough labels, skip this sample
                if osp.exists(out_img):
                    os.remove(out_img)
                continue
            
            made += 1
            total += 1
        
        print(f"[{seg_name_t}] Generated {made} images (target: {per_segment})")
    
    print(f"\nTotal generated: {total} images")
    
    if split_during_generation:
        # Create dataset.yaml directly
        from utils.yolo_utils import create_dataset_yaml
        create_dataset_yaml(output_dir)
        print(f"Output directory (with train/val split): {output_dir}")
    else:
        print(f"Output directory: {output_dir}")


def split_occlusion_data(occlusion_dir: str, output_dir: str, val_ratio: float = 0.1, seed: int = 0):
    """
    Split occlusion data into train/val sets.
    
    Args:
        occlusion_dir: Directory containing images/ and labels/
        output_dir: Output directory for split dataset
        val_ratio: Validation ratio
        seed: Random seed
    """
    img_dir = Path(occlusion_dir) / "images"
    lbl_dir = Path(occlusion_dir) / "labels"
    
    if not img_dir.exists() or not lbl_dir.exists():
        print(f"Error: Missing images/ or labels/ in {occlusion_dir}")
        return
    
    # Find all image-label pairs
    pairs = []
    for img_file in sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png")):
        lbl_file = lbl_dir / f"{img_file.stem}.txt"
        if lbl_file.exists():
            pairs.append((str(img_file), str(lbl_file)))
    
    if not pairs:
        print("Error: No image-label pairs found")
        return
    
    # Split
    random.Random(seed).shuffle(pairs)
    n_val = max(1, int(round(len(pairs) * val_ratio)))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]
    
    print(f"Total: {len(pairs)} -> Train: {len(train_pairs)}, Val: {len(val_pairs)}")
    
    # Create output directories
    for split in ["train", "val"]:
        os.makedirs(osp.join(output_dir, "images", split), exist_ok=True)
        os.makedirs(osp.join(output_dir, "labels", split), exist_ok=True)
    
    # Copy files
    for split, pairs_split in [("train", train_pairs), ("val", val_pairs)]:
        for img_path, lbl_path in pairs_split:
            img_dst = osp.join(output_dir, "images", split, Path(img_path).name)
            lbl_dst = osp.join(output_dir, "labels", split, Path(lbl_path).name)
            
            import shutil
            shutil.copy2(img_path, img_dst)
            shutil.copy2(lbl_path, lbl_dst)
    
    # Create dataset.yaml
    create_dataset_yaml(output_dir)
    print(f"Split dataset created: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate occlusion augmentation data")
    parser.add_argument("--config", type=str, default="config.yaml",
                       help="Path to config file")
    parser.add_argument("--video-root", type=str, default=None,
                       help="Override video root from config")
    parser.add_argument("--annotation-root", type=str, default=None,
                       help="Override annotation root from config")
    parser.add_argument("--output-dir", type=str, default=None,
                       help="Override output directory from config")
    parser.add_argument("--per-segment", type=int, default=None,
                       help="Override per_segment from config")
    parser.add_argument("--split-only", action="store_true",
                       help="Only split existing occlusion data, don't generate")
    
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
    
    occlusion_config = config.get("occlusion_data", {})
    data_config = config.get("data", {})
    
    if args.split_only:
        # Only split existing data
        occlusion_dir = args.output_dir or occlusion_config.get("output_dir", "yolo_finetune/datasets/occlusion")
        output_dir = occlusion_dir + "_split"
        val_ratio = occlusion_config.get("split", {}).get("val_ratio", 0.1)
        split_occlusion_data(occlusion_dir, output_dir, val_ratio)
        return
    
    # Generate occlusion data
    video_root = args.video_root or data_config.get("video_root", "yolo_finetune/4_fish_data")
    annotation_root = args.annotation_root or data_config.get("annotation_root", "yolo_finetune/results")
    annotation_pattern = data_config.get("annotation_pattern", "sam2_*_segment_*.csv")
    output_dir = args.output_dir or occlusion_config.get("output_dir", "yolo_finetune/datasets/occlusion")
    per_segment = args.per_segment or occlusion_config.get("per_segment", 120)
    
    iou_min = occlusion_config.get("iou_min", 0.25)
    iou_max = occlusion_config.get("iou_max", 0.65)
    use_sam = occlusion_config.get("use_sam", False)
    sam_cfg = occlusion_config.get("sam_cfg")
    sam_ckpt = occlusion_config.get("sam_ckpt")
    device = occlusion_config.get("device", "cuda:0")
    rotate_deg = occlusion_config.get("rotate_deg", 10.0)
    scale_jit = occlusion_config.get("scale_jit", 0.15)
    seed = occlusion_config.get("seed", 0)
    
    val_ratio = occlusion_config.get("split", {}).get("val_ratio", 0.1)
    
    # Generate occlusion data directly with train/val split
    generate_occlusion_data(
        video_root=video_root,
        annotation_root=annotation_root,
        output_dir=output_dir,
        per_segment=per_segment,
        iou_min=iou_min,
        iou_max=iou_max,
        use_sam=use_sam,
        sam_cfg=sam_cfg,
        sam_ckpt=sam_ckpt,
        device=device,
        rotate_deg=rotate_deg,
        scale_jit=scale_jit,
        seed=seed,
        annotation_pattern=annotation_pattern,
        val_ratio=val_ratio,
        split_during_generation=True  # Generate directly with train/val split
    )
    
    print(f"\nOcclusion data generation completed")
    print(f"Output directory (with train/val split): {output_dir}")


if __name__ == "__main__":
    main()

