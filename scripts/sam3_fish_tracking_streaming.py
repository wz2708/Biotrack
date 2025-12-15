#!/usr/bin/env python3
"""
SAM 3 Fish Tracking - Streaming/Real-time Version

This script uses SAM 3's lower-level tracker API with memory optimization:
- offload_video_to_cpu: Store video frames on CPU, load to GPU only when needed
- offload_state_to_cpu: Store inference state on CPU to save GPU memory
- Streaming processing: Process frames one by one or in small batches

This approach should use significantly less GPU memory than the video predictor API.
"""

import argparse
import cv2
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import json
import os
import gc
from tqdm import tqdm

from sam3.model_builder import build_sam3_video_model


def yolo_to_sam3_points(yolo_boxes: List[Tuple], img_width: int, img_height: int) -> List[List[List[int]]]:
    """
    Convert YOLO boxes to SAM 3 point prompts (center of box)
    
    Args:
        yolo_boxes: List of (x1, y1, x2, y2, conf) tuples
        img_width: Image width
        img_height: Image height
    
    Returns:
        List of point prompts in format [[[x, y]]] for each object
    """
    points = []
    for box in yolo_boxes:
        x1, y1, x2, y2 = box[:4]
        # Use center of box as point prompt
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        points.append([[[center_x, center_y]]])
    return points


def yolo_to_sam3_boxes(yolo_boxes: List[Tuple], img_width: int, img_height: int) -> List[List[float]]:
    """
    Convert YOLO boxes to SAM 3 box format (relative coordinates)
    
    Args:
        yolo_boxes: List of (x1, y1, x2, y2, conf) tuples
        img_width: Image width
        img_height: Image height
    
    Returns:
        List of boxes in format [[x_min, y_min, x_max, y_max]] (relative coords 0-1)
    """
    boxes = []
    for box in yolo_boxes:
        x1, y1, x2, y2 = box[:4]
        # Convert to relative coordinates
        rel_x1 = x1 / img_width
        rel_y1 = y1 / img_height
        rel_x2 = x2 / img_width
        rel_y2 = y2 / img_height
        boxes.append([rel_x1, rel_y1, rel_x2, rel_y2])
    return boxes


def load_yolo_detections(video_path: str, model_path: str, frame_idx: int = 0, conf_thresh: float = 0.3):
    """
    Load YOLO detections for the first frame (for initialization)
    """
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        
        # Read specific frame
        cap = cv2.VideoCapture(video_path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            return []
        
        # Run detection
        results = model(frame, conf=conf_thresh, verbose=False)
        boxes = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                boxes.append((x1, y1, x2, y2, conf))
        
        return boxes
    except ImportError:
        print("Warning: ultralytics not available, skipping YOLO initialization")
        return []


def visualize_tracking_results(frame: np.ndarray, masks: Dict[int, np.ndarray], frame_idx: int) -> np.ndarray:
    """
    Visualize SAM 3 tracking results on a frame
    
    Args:
        frame: Input frame (BGR)
        masks: Dict mapping obj_id to mask (bool array)
        frame_idx: Current frame index
    
    Returns:
        Visualized frame
    """
    vis_frame = frame.copy()
    h, w = vis_frame.shape[:2]
    
    # Color palette for different fish
    colors = [
        (0, 255, 0),    # Green
        (255, 0, 0),    # Blue
        (0, 0, 255),    # Red
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
    ]
    
    for obj_id, mask in masks.items():
        color = colors[obj_id % len(colors)]
        
        # Ensure mask matches frame size
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h)) > 0
        
        # Draw mask overlay
        mask_colored = np.zeros_like(vis_frame)
        mask_colored[mask] = color
        vis_frame = cv2.addWeighted(vis_frame, 0.7, mask_colored, 0.3, 0)
        
        # Draw bounding box from mask
        if np.any(mask):
            y_coords, x_coords = np.where(mask)
            if len(x_coords) > 0 and len(y_coords) > 0:
                x1, y1 = int(x_coords.min()), int(y_coords.min())
                x2, y2 = int(x_coords.max()), int(y_coords.max())
                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(vis_frame, f"ID:{obj_id}", (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Add frame number
    cv2.putText(vis_frame, f"Frame: {frame_idx}", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    return vis_frame


def track_fish_with_sam3_streaming(
    video_path: str,
    output_path: str,
    num_fish: int = 4,
    init_method: str = "yolo",  # "yolo" or "points"
    yolo_model_path: Optional[str] = None,
    conf_thresh: float = 0.3,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    save_video: bool = True,
    save_trajectories: bool = True,
    offload_video_to_cpu: bool = True,
    offload_state_to_cpu: bool = True,
    segment_frames: Optional[int] = None,  # If None, process entire video at once
):
    """
    Track fish in video using SAM 3 streaming API with memory optimization
    
    Args:
        video_path: Path to input video
        output_path: Path to save output video
        num_fish: Number of fish to track (fixed)
        init_method: "yolo" for YOLO detection, "points" for manual point selection
        yolo_model_path: Path to YOLO model (required if init_method="yolo")
        conf_thresh: Confidence threshold for YOLO
        start_frame: Starting frame index
        end_frame: Ending frame index (None for all frames)
        save_video: Whether to save output video
        save_trajectories: Whether to save trajectory data
        offload_video_to_cpu: Store video frames on CPU (saves GPU memory)
        offload_state_to_cpu: Store inference state on CPU (saves GPU memory, slower)
        segment_frames: Process video in segments of this many frames (None = process all at once)
    """
    print("=" * 60)
    print("SAM 3 Fish Tracking (Streaming API with Memory Optimization)")
    print("=" * 60)
    print(f"Video: {video_path}")
    print(f"Number of fish: {num_fish}")
    print(f"Initialization method: {init_method}")
    print(f"Memory optimization: offload_video_to_cpu={offload_video_to_cpu}, offload_state_to_cpu={offload_state_to_cpu}")
    
    # Get video info
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    if end_frame is None:
        end_frame = total_frames
    
    frames_to_process = end_frame - start_frame
    print(f"\nVideo info: {total_frames} frames, {fps:.2f} FPS, {width}x{height}")
    print(f"Processing: frames {start_frame} to {end_frame} ({frames_to_process} frames)")
    
    # Check GPU memory
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Total GPU memory: {total_memory:.2f} GB")
    
    # Build SAM 3 video model and get tracker
    print(f"\n[1/4] Building SAM 3 video model...")
    sam3_model = build_sam3_video_model()
    predictor = sam3_model.tracker
    # Share backbone with detector for efficiency
    predictor.backbone = sam3_model.detector.backbone
    
    # Clear cache after model loading
    torch.cuda.empty_cache()
    
    # Prepare initialization
    print(f"\n[2/4] Preparing initialization on frame {start_frame}...")
    
    init_boxes = None
    init_obj_ids = None
    
    if init_method == "yolo" and yolo_model_path:
        print("  Using YOLO for initialization...")
        yolo_boxes = load_yolo_detections(video_path, yolo_model_path, start_frame, conf_thresh)
        
        if len(yolo_boxes) == 0:
            print("  Warning: No YOLO detections found")
            return
        else:
            # Convert YOLO boxes directly to SAM 3 box format (relative coordinates)
            boxes_list = yolo_to_sam3_boxes(yolo_boxes[:num_fish], width, height)
            init_boxes = boxes_list
            init_obj_ids = list(range(min(len(boxes_list), num_fish)))
            print(f"  Found {len(init_obj_ids)} detections for initialization (using bbox)")
    
    # Process video
    if segment_frames is None or segment_frames >= frames_to_process:
        # Process entire video at once
        print(f"\n[3/4] Processing entire video ({frames_to_process} frames)...")
        all_masks = process_video_streaming(
            predictor=predictor,
            video_path=video_path,
            start_frame=start_frame,
            end_frame=end_frame,
            init_boxes=init_boxes,
            init_obj_ids=init_obj_ids,
            offload_video_to_cpu=offload_video_to_cpu,
            offload_state_to_cpu=offload_state_to_cpu,
        )
    else:
        # Process in segments
        num_segments = (frames_to_process + segment_frames - 1) // segment_frames
        print(f"\n[3/4] Processing in {num_segments} segment(s) of {segment_frames} frames...")
        
        all_masks = {}
        for seg_idx in range(num_segments):
            seg_start = start_frame + seg_idx * segment_frames
            seg_end = min(seg_start + segment_frames, end_frame)
            seg_frames = seg_end - seg_start
            
            print(f"\n  Segment {seg_idx + 1}/{num_segments}: frames {seg_start} to {seg_end} ({seg_frames} frames)")
            
            # For first segment, use initialization; for others, use boxes from last frame of previous segment
            if seg_idx == 0:
                seg_init_boxes = init_boxes
                seg_init_obj_ids = init_obj_ids
            else:
                # Get masks from last frame of previous segment as initialization
                last_frame_masks = {k: v for k, v in all_masks.items() if seg_start - 1 in v}
                if len(last_frame_masks) > 0:
                    # Convert masks to boxes (bbox from mask)
                    seg_init_boxes = []
                    seg_init_obj_ids = []
                    for obj_id, frame_masks in last_frame_masks.items():
                        if seg_start - 1 in frame_masks:
                            mask = frame_masks[seg_start - 1]
                            if np.any(mask):
                                y_coords, x_coords = np.where(mask)
                                # Get bbox from mask
                                x1, y1 = float(x_coords.min()), float(y_coords.min())
                                x2, y2 = float(x_coords.max()), float(y_coords.max())
                                # Convert to relative coordinates
                                rel_box = [x1 / width, y1 / height, x2 / width, y2 / height]
                                seg_init_boxes.append(rel_box)
                                seg_init_obj_ids.append(obj_id)
                else:
                    seg_init_boxes = None
                    seg_init_obj_ids = None
            
            segment_masks = process_video_streaming(
                predictor=predictor,
                video_path=video_path,
                start_frame=seg_start,
                end_frame=seg_end,
                init_boxes=seg_init_boxes,
                init_obj_ids=seg_init_obj_ids,
                offload_video_to_cpu=offload_video_to_cpu,
                offload_state_to_cpu=offload_state_to_cpu,
            )
            
            # Merge segment results
            for obj_id, frame_masks in segment_masks.items():
                if obj_id not in all_masks:
                    all_masks[obj_id] = {}
                all_masks[obj_id].update(frame_masks)
            
            # Clear GPU cache between segments
            torch.cuda.empty_cache()
            gc.collect()
            
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated() / 1024**3
                print(f"    GPU memory: {allocated:.2f} GB allocated")
    
    print(f"\n  Total frames processed: {sum(len(masks) for masks in all_masks.values())}")
    
    # Save results
    print(f"\n[4/4] Saving results...")
    
    if save_video:
        print(f"  Saving video to: {output_path}")
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        cap = cv2.VideoCapture(video_path)
        frame_idx = 0
        
        pbar = tqdm(total=end_frame, desc="Writing video")
        while frame_idx < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Get masks for this frame
            frame_masks = {}
            for obj_id, masks_dict in all_masks.items():
                if frame_idx in masks_dict:
                    frame_masks[obj_id] = masks_dict[frame_idx]
            
            if len(frame_masks) > 0:
                frame = visualize_tracking_results(frame, frame_masks, frame_idx)
            
            out.write(frame)
            frame_idx += 1
            pbar.update(1)
        
        pbar.close()
        cap.release()
        out.release()
        print(f"  Video saved")
    
    if save_trajectories:
        traj_path = output_path.replace('.mp4', '_trajectories.json')
        print(f"  Saving trajectories to: {traj_path}")
        
        trajectories = {}
        for obj_id, masks_dict in all_masks.items():
            trajectories[obj_id] = []
            for frame_idx, mask in masks_dict.items():
                if np.any(mask):
                    y_coords, x_coords = np.where(mask)
                    x1, y1 = float(x_coords.min()), float(y_coords.min())
                    x2, y2 = float(x_coords.max()), float(y_coords.max())
                    
                    trajectories[obj_id].append({
                        'frame': int(frame_idx),
                        'bbox': [x1, y1, x2, y2]
                    })
        
        with open(traj_path, 'w') as f:
            json.dump(trajectories, f, indent=2)
        print(f"  Trajectories saved: {len(trajectories)} objects")
    
    print("\n" + "=" * 60)
    print("Tracking completed!")
    print("=" * 60)


def process_video_streaming(
    predictor,
    video_path: str,
    start_frame: int,
    end_frame: int,
    init_boxes: Optional[List],
    init_obj_ids: Optional[List[int]],
    offload_video_to_cpu: bool = True,
    offload_state_to_cpu: bool = True,
) -> Dict[int, Dict[int, np.ndarray]]:
    """
    Process video segment using SAM 3 streaming API
    
    Returns:
        Dict mapping obj_id to dict mapping frame_idx to mask
    """
    # Extract segment to temporary video file
    import tempfile
    
    cap = cv2.VideoCapture(video_path)
    ret, first_frame = cap.read()
    height, width = first_frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    
    num_frames = end_frame - start_frame
    
    # Create temporary video file for segment
    temp_video = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
    temp_video_path = temp_video.name
    temp_video.close()
    
    # Extract segment frames to temp video
    print(f"    Extracting {num_frames} frames to temporary video...")
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_video_path, fourcc, fps, (width, height))
    
    for i in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
    
    cap.release()
    out.release()
    
    # Initialize inference state with video path (frames will be loaded with offload option)
    print(f"    Initializing inference state...")
    inference_state = predictor.init_state(
        video_path=temp_video_path,
        offload_video_to_cpu=offload_video_to_cpu,
        offload_state_to_cpu=offload_state_to_cpu,
    )
    
    # Add initialization boxes on first frame (frame 0 in segment)
    if init_boxes is not None and init_obj_ids is not None:
        print(f"    Adding initialization boxes for {len(init_obj_ids)} objects...")
        for obj_id, box in zip(init_obj_ids, init_boxes):
            # box format: [x_min, y_min, x_max, y_max] in relative coordinates (0-1)
            # Convert to tensor format expected by SAM 3: [[x_min, y_min], [x_max, y_max]]
            # SAM 3 expects box as [[x_min, y_min], [x_max, y_max]] which can be reshaped to (1, 2, 2)
            x_min, y_min, x_max, y_max = box
            box_tensor = torch.tensor([[x_min, y_min], [x_max, y_max]], dtype=torch.float32)
            
            predictor.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=0,
                obj_id=obj_id,
                box=box_tensor,
                clear_old_points=True,
                rel_coordinates=True,  # Box is already in relative coords
            )
    
    # Consolidate temporary outputs into output_dict before propagating
    # This is necessary because add_new_points_or_box only adds to temp_output_dict_per_obj
    # We need to run the memory encoder to generate maskmem_features for tracking
    print(f"    Consolidating initialization outputs...")
    predictor.propagate_in_video_preflight(inference_state, run_mem_encoder=True)
    
    # Propagate tracking through video
    print(f"    Propagating tracking...")
    all_masks = {}
    
    # propagate_in_video returns (frame_idx, obj_ids, low_res_masks, video_res_masks, obj_scores)
    for frame_idx, obj_ids, low_res_masks, video_res_masks, obj_scores in tqdm(
        predictor.propagate_in_video(
            inference_state=inference_state,
            start_frame_idx=0,
            max_frame_num_to_track=num_frames,
            reverse=False,
        ),
        total=num_frames,
        desc="Tracking"
    ):
        # Convert masks to numpy and store
        for obj_id, mask in zip(obj_ids, video_res_masks):
            if obj_id not in all_masks:
                all_masks[obj_id] = {}
            
            # Convert tensor mask to numpy
            if isinstance(mask, torch.Tensor):
                mask_np = mask[0].cpu().numpy() > 0.0 if mask.dim() > 2 else mask.cpu().numpy() > 0.0
            else:
                mask_np = np.array(mask) > 0.0
            
            # Resize to original video size if needed
            if mask_np.shape[:2] != (height, width):
                mask_np = cv2.resize(mask_np.astype(np.uint8), (width, height)) > 0
            
            global_frame_idx = start_frame + frame_idx
            all_masks[obj_id][global_frame_idx] = mask_np
    
    # Clean up temp video
    os.unlink(temp_video_path)
    
    # Clear GPU cache
    torch.cuda.empty_cache()
    gc.collect()
    
    return all_masks


def main():
    parser = argparse.ArgumentParser(
        description="Track fish in video using SAM 3 streaming API (memory-optimized)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument('--video', default='4_fish/0_3min.mp4',
                       help='Input video path')
    parser.add_argument('--output', default='outputs/sam3_streaming_test.mp4',
                       help='Output video path')
    parser.add_argument('--num-fish', type=int, default=4,
                       help='Number of fish to track (default: 4)')
    parser.add_argument('--init-method', type=str, default='yolo',
                       choices=['yolo', 'points'],
                       help='Initialization method: yolo detection or manual points')
    parser.add_argument('--yolo-model', type=str, default='yolo_finetune/runs/train/yolo_occlusion_v10x/weights/best.pt',
                       help='Path to YOLO model (required if --init-method=yolo)')
    parser.add_argument('--conf-thresh', type=float, default=0.3,
                       help='YOLO confidence threshold (default: 0.3)')
    parser.add_argument('--start-frame', type=int, default=0,
                       help='Starting frame index (default: 0)')
    parser.add_argument('--end-frame', type=int, default=1000,
                       help='Ending frame index (default: 1000)')
    parser.add_argument('--no-video', action='store_true',
                       help='Do not save output video')
    parser.add_argument('--no-trajectories', action='store_true',
                       help='Do not save trajectory files')
    parser.add_argument('--segment-frames', type=int, default=500,
                       help='Process video in segments of this many frames (None = process all at once)')
    parser.add_argument('--no-offload-video', action='store_true',
                       help='Disable offloading video to CPU (uses more GPU memory)')
    parser.add_argument('--no-offload-state', action='store_true',
                       help='Disable offloading state to CPU (uses more GPU memory, faster)')
    
    args = parser.parse_args()
    
    if args.init_method == 'yolo' and args.yolo_model is None:
        parser.error("--yolo-model is required when --init-method=yolo")
    
    track_fish_with_sam3_streaming(
        video_path=args.video,
        output_path=args.output,
        num_fish=args.num_fish,
        init_method=args.init_method,
        yolo_model_path=args.yolo_model,
        conf_thresh=args.conf_thresh,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        save_video=not args.no_video,
        save_trajectories=not args.no_trajectories,
        offload_video_to_cpu=not args.no_offload_video,
        offload_state_to_cpu=not args.no_offload_state,
        segment_frames=args.segment_frames,
    )


if __name__ == "__main__":
    main()

