#!/usr/bin/env python3
"""
SAM 3 Video Tracking Script

Unified script for tracking objects in videos using SAM 3.
Supports text prompts (natural language) and YOLO initialization.
Processes videos from start to end with optional segmentation for memory efficiency.
"""

import argparse
import cv2
import numpy as np
import torch
import os
import os.path as osp
import tempfile
import shutil
import gc
import json
import csv
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm

from sam3.model_builder import build_sam3_video_predictor


def yolo_to_sam3_boxes(yolo_boxes: List[Tuple], img_width: int, img_height: int) -> List[List[float]]:
    """
    Convert YOLO boxes (x1, y1, x2, y2) to SAM 3 relative coordinates [x, y, w, h] (0-1 range)
    
    Args:
        yolo_boxes: List of (x1, y1, x2, y2, conf) tuples
        img_width: Image width
        img_height: Image height
    
    Returns:
        List of [x, y, w, h] in relative coordinates (0-1)
    """
    sam3_boxes = []
    for box in yolo_boxes:
        x1, y1, x2, y2 = box[:4]
        x = x1 / img_width
        y = y1 / img_height
        w = (x2 - x1) / img_width
        h = (y2 - y1) / img_height
        sam3_boxes.append([x, y, w, h])
    return sam3_boxes


def load_yolo_detections(video_path: str, model_path: str, frame_idx: int = 0, conf_thresh: float = 0.3):
    """
    Load YOLO detections for a specific frame
    
    Args:
        video_path: Path to video file
        model_path: Path to YOLO model
        frame_idx: Frame index to detect
        conf_thresh: Confidence threshold
    
    Returns:
        List of (x1, y1, x2, y2, conf) tuples
    """
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            return []
        
        results = model(frame, conf=conf_thresh, verbose=False)
        boxes = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                boxes.append((x1, y1, x2, y2, conf))
        
        return boxes
    except ImportError:
        return []


def mask_area(mask: np.ndarray) -> float:
    """
    Calculate mask area (number of True pixels)
    
    Args:
        mask: Boolean mask array
    
    Returns:
        Area as float
    """
    return float(np.sum(mask))


def mask_to_bbox(mask: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Extract bounding box from mask
    
    Args:
        mask: Boolean mask array
    
    Returns:
        (x1, y1, x2, y2) bounding box coordinates
    """
    if not np.any(mask):
        return (0.0, 0.0, 0.0, 0.0)
    
    y_coords, x_coords = np.where(mask)
    x1 = float(x_coords.min())
    y1 = float(y_coords.min())
    x2 = float(x_coords.max())
    y2 = float(y_coords.max())
    return (x1, y1, x2, y2)


def visualize_tracking_results(frame: np.ndarray, outputs: Dict, frame_idx: int) -> np.ndarray:
    """
    Visualize SAM 3 tracking results on a frame
    
    Args:
        frame: Input frame (BGR)
        outputs: SAM 3 outputs dict
        frame_idx: Current frame index
    
    Returns:
        Visualized frame
    """
    vis_frame = frame.copy()
    h, w = vis_frame.shape[:2]
    
    colors = [
        (0, 255, 0),    # Green
        (255, 0, 0),    # Blue
        (0, 0, 255),    # Red
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
    ]
    
    if isinstance(outputs, dict):
        masks = outputs.get('masks', [])
        obj_ids = outputs.get('obj_ids', [])
        
        if len(masks) == 0:
            if 'masklets' in outputs:
                masks = outputs['masklets']
            elif 'segmentation' in outputs:
                masks = [outputs['segmentation']]
        
        if len(obj_ids) == 0 and len(masks) > 0:
            obj_ids = list(range(len(masks)))
    else:
        return vis_frame
    
    if len(masks) == 0:
        return vis_frame
    
    for i, (mask, obj_id) in enumerate(zip(masks, obj_ids)):
        color = colors[obj_id % len(colors)]
        
        if isinstance(mask, torch.Tensor):
            if mask.dim() > 2:
                mask = mask[0]
            mask_bool = mask.cpu().numpy() > 0.0
        else:
            mask_bool = np.array(mask) > 0.0
        
        if mask_bool.shape[:2] != (h, w):
            mask_bool = cv2.resize(mask_bool.astype(np.uint8), (w, h)) > 0
        
        mask_colored = np.zeros_like(vis_frame)
        mask_colored[mask_bool] = color
        vis_frame = cv2.addWeighted(vis_frame, 0.7, mask_colored, 0.3, 0)
        
        if np.any(mask_bool):
            x1, y1, x2, y2 = mask_to_bbox(mask_bool)
            cv2.rectangle(vis_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(vis_frame, f"ID:{obj_id}", (int(x1), int(y1) - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    cv2.putText(vis_frame, f"Frame: {frame_idx}", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    return vis_frame


def extract_frames_segment(
    video_path: str,
    output_dir: str,
    start_frame: int,
    end_frame: int,
    segment_start_idx: int = 0,
):
    """
    Extract frames from video segment to a directory
    
    Args:
        video_path: Input video path
        output_dir: Output directory for frames
        start_frame: Starting frame index in video
        end_frame: Ending frame index in video (exclusive)
        segment_start_idx: Starting index for frame filenames
    
    Returns:
        Number of frames extracted
    """
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    frame_count = 0
    for i in range(start_frame, end_frame):
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_filename = os.path.join(output_dir, f"{segment_start_idx + frame_count:06d}.jpg")
        cv2.imwrite(frame_filename, frame)
        frame_count += 1
    
    cap.release()
    return frame_count


def process_segment(
    predictor,
    frames_dir: str,
    segment_idx: int,
    num_objects: int,
    init_method: str,
    yolo_model_path: Optional[str],
    text_prompt: str,
    conf_thresh: float,
    segment_start_frame: int,
    use_yolo_init: bool = False,
    init_boxes: Optional[List] = None,
):
    """
    Process a single video segment with SAM 3
    
    Returns:
        outputs_per_frame: Dict mapping frame_idx to outputs
    """
    response = predictor.handle_request(
        request=dict(
            type="start_session",
            resource_path=frames_dir,
        )
    )
    session_id = response["session_id"]
    
    if segment_idx == 0:
        if use_yolo_init and init_boxes is not None:
            for i, box in enumerate(init_boxes[:num_objects]):
                predictor.handle_request(
                    request=dict(
                        type="add_prompt",
                        session_id=session_id,
                        frame_index=0,
                        bounding_boxes=[box],
                        obj_id=i,
                    )
                )
        else:
            predictor.handle_request(
                request=dict(
                    type="add_prompt",
                    session_id=session_id,
                    frame_index=0,
                    text=text_prompt,
                )
            )
    else:
        predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=0,
                text=text_prompt,
            )
        )
    
    outputs_per_frame = {}
    for response in predictor.handle_stream_request(
        request=dict(
            type="propagate_in_video",
            session_id=session_id,
        )
    ):
        frame_idx = response["frame_index"]
        outputs = response["outputs"]
        
        if isinstance(outputs, dict):
            cpu_outputs = {}
            for key, value in outputs.items():
                if isinstance(value, (list, tuple)):
                    cpu_value = []
                    for item in value:
                        if isinstance(item, torch.Tensor):
                            cpu_value.append(item.cpu())
                        else:
                            cpu_value.append(item)
                    cpu_outputs[key] = cpu_value
                elif isinstance(value, torch.Tensor):
                    cpu_outputs[key] = value.cpu()
                else:
                    cpu_outputs[key] = value
            outputs = cpu_outputs
        
        global_frame_idx = segment_start_frame + frame_idx
        outputs_per_frame[global_frame_idx] = outputs
    
    predictor.handle_request(
        request=dict(
            type="close_session",
            session_id=session_id,
        )
    )
    
    torch.cuda.empty_cache()
    gc.collect()
    
    return outputs_per_frame


def track_video(
    video_path: str,
    output_video_path: str,
    output_csv_path: str,
    num_objects: int = 4,
    init_method: str = "text",
    yolo_model_path: Optional[str] = None,
    text_prompt: str = "black fish",
    conf_thresh: float = 0.3,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    save_video: bool = True,
    segment_frames: int = 500,
):
    """
    Track objects in video using SAM 3
    
    Args:
        video_path: Path to input video
        output_video_path: Path to save output video
        output_csv_path: Path to save CSV results
        num_objects: Number of objects to track
        init_method: "text" for text prompts, "yolo" for YOLO box initialization
        yolo_model_path: Path to YOLO model (required if init_method="yolo")
        text_prompt: Text prompt for SAM 3
        conf_thresh: Confidence threshold for YOLO
        start_frame: Starting frame index
        end_frame: Ending frame index (None for all frames)
        save_video: Whether to save output video
        segment_frames: Number of frames per segment
    """
    print(f"Processing video: {video_path}")
    print(f"Objects: {num_objects}, Init: {init_method}, Segments: {segment_frames} frames")
    
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    if end_frame is None:
        end_frame = total_frames
    
    frames_to_process = end_frame - start_frame
    num_segments = (frames_to_process + segment_frames - 1) // segment_frames
    
    init_boxes = None
    if init_method == "yolo" and yolo_model_path:
        yolo_boxes = load_yolo_detections(video_path, yolo_model_path, start_frame, conf_thresh)
        if len(yolo_boxes) == 0:
            print("Warning: No YOLO detections found, falling back to text prompts")
            init_method = "text"
        else:
            sam3_boxes = yolo_to_sam3_boxes(yolo_boxes[:num_objects], width, height)
            init_boxes = sam3_boxes[:num_objects]
    
    predictor = build_sam3_video_predictor(gpus_to_use=[torch.cuda.current_device()])
    torch.cuda.empty_cache()
    
    all_outputs_per_frame = {}
    
    with tqdm(total=num_segments, desc="Processing segments") as pbar:
        for seg_idx in range(num_segments):
            seg_start = start_frame + seg_idx * segment_frames
            seg_end = min(seg_start + segment_frames, end_frame)
            
            temp_dir = tempfile.mkdtemp(prefix=f"sam3_seg_{seg_idx}_")
            extract_frames_segment(video_path, temp_dir, seg_start, seg_end, 0)
            
            segment_outputs = process_segment(
                predictor=predictor,
                frames_dir=temp_dir,
                segment_idx=seg_idx,
                num_objects=num_objects,
                init_method=init_method,
                yolo_model_path=yolo_model_path,
                text_prompt=text_prompt,
                conf_thresh=conf_thresh,
                segment_start_frame=seg_start,
                use_yolo_init=(seg_idx == 0 and init_boxes is not None),
                init_boxes=init_boxes,
            )
            
            all_outputs_per_frame.update(segment_outputs)
            shutil.rmtree(temp_dir)
            torch.cuda.empty_cache()
            gc.collect()
            pbar.update(1)
    
    if save_video:
        os.makedirs(osp.dirname(output_video_path) if osp.dirname(output_video_path) else '.', exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        cap = cv2.VideoCapture(video_path)
        frame_idx = 0
        
        with tqdm(total=end_frame, desc="Writing video") as pbar:
            while frame_idx < end_frame:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_idx in all_outputs_per_frame:
                    frame = visualize_tracking_results(frame, all_outputs_per_frame[frame_idx], frame_idx)
                
                out.write(frame)
                frame_idx += 1
                pbar.update(1)
        
        cap.release()
        out.release()
    
    os.makedirs(osp.dirname(output_csv_path) if osp.dirname(output_csv_path) else '.', exist_ok=True)
    
    with open(output_csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame_id', 'object_id', 'bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2', 'mask_area'])
        
        for frame_idx in sorted(all_outputs_per_frame.keys()):
            outputs = all_outputs_per_frame[frame_idx]
            if not isinstance(outputs, dict):
                continue
            
            masks = outputs.get('masks', [])
            obj_ids = outputs.get('obj_ids', [])
            
            if len(masks) == 0:
                if 'masklets' in outputs:
                    masks = outputs['masklets']
                elif 'segmentation' in outputs:
                    masks = [outputs['segmentation']]
            
            if len(obj_ids) == 0 and len(masks) > 0:
                obj_ids = list(range(len(masks)))
            
            for mask, obj_id in zip(masks, obj_ids):
                if isinstance(mask, torch.Tensor):
                    if mask.dim() > 2:
                        mask = mask[0]
                    mask_bool = mask.cpu().numpy() > 0.0
                else:
                    mask_bool = np.array(mask) > 0.0
                
                if mask_bool.shape[:2] != (height, width):
                    mask_bool = cv2.resize(mask_bool.astype(np.uint8), (width, height)) > 0
                
                area = mask_area(mask_bool)
                x1, y1, x2, y2 = mask_to_bbox(mask_bool)
                
                writer.writerow([frame_idx, obj_id, x1, y1, x2, y2, area])
    
    print(f"Completed: {len(all_outputs_per_frame)} frames processed")
    print(f"Output: {output_video_path if save_video else 'N/A'}, {output_csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Track objects in video using SAM 3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument('--video', type=str, default="4_fish_data/segment_0002/segment_0002.mp4", help='Input video path')
    parser.add_argument('--output-video', type=str, default="4_fish_data/segment_0002/sam3_segment_0002.mp4", help='Output video path (default: auto-generated)')
    parser.add_argument('--output-csv', type=str, default="4_fish_data/segment_0002/sam3_segment_0002.csv", help='Output CSV path (default: auto-generated)')
    parser.add_argument('--num-objects', type=int, default=4, help='Number of objects to track (default: 4)')
    parser.add_argument('--init-method', type=str, default='text', choices=['text', 'yolo'], help='Initialization method: text prompt or YOLO detection')
    parser.add_argument('--yolo-model', type=str, default="yolo_finetune/runs/train/yolo_occlusion_v10x/weights/best.pt", help='Path to YOLO model (required if --init-method=yolo)')
    parser.add_argument('--text-prompt', type=str, default='black fish', help='Text prompt for SAM 3 (default: "black fish")')
    parser.add_argument('--conf-thresh', type=float, default=0.3, help='YOLO confidence threshold (default: 0.3)')
    parser.add_argument('--start-frame', type=int, default=0, help='Starting frame index (default: 0)')
    parser.add_argument('--end-frame', type=int, default=None, help='Ending frame index (default: all frames)')
    parser.add_argument('--no-video', action='store_true', help='Do not save output video')
    parser.add_argument('--segment-frames', type=int, default=500, help='Number of frames per segment (default: 500). Reduce if running out of memory.')
    
    args = parser.parse_args()
    
    if args.init_method == 'yolo' and args.yolo_model is None:
        parser.error("--yolo-model is required when --init-method=yolo")
    
    if not osp.exists(args.video):
        parser.error(f"Video file not found: {args.video}")
    
    if args.yolo_model and not osp.exists(args.yolo_model):
        parser.error(f"YOLO model file not found: {args.yolo_model}")
    
    if args.output_video is None:
        base_name = osp.splitext(osp.basename(args.video))[0]
        output_dir = osp.join("results", base_name)
        os.makedirs(output_dir, exist_ok=True)
        args.output_video = osp.join(output_dir, f"sam3_{base_name}.mp4")
    
    if args.output_csv is None:
        base_name = osp.splitext(osp.basename(args.video))[0]
        output_dir = osp.join("results", base_name)
        os.makedirs(output_dir, exist_ok=True)
        args.output_csv = osp.join(output_dir, f"sam3_{base_name}.csv")
    
    track_video(
        video_path=args.video,
        output_video_path=args.output_video,
        output_csv_path=args.output_csv,
        num_objects=args.num_objects,
        init_method=args.init_method,
        yolo_model_path=args.yolo_model,
        text_prompt=args.text_prompt,
        conf_thresh=args.conf_thresh,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        save_video=not args.no_video,
        segment_frames=args.segment_frames,
    )


if __name__ == "__main__":
    main()

