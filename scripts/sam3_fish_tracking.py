#!/usr/bin/env python3
"""
SAM 3 Fish Tracking - Apply SAM 3 to electric fish video tracking

This script uses SAM 3 for tracking multiple fish in videos, replacing the 
YOLO + custom tracker approach with SAM 3's built-in video tracking capabilities.
"""

import argparse
import cv2
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import json
import os
import tempfile
import shutil
import gc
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
        # Convert to relative coordinates [x, y, w, h]
        x = x1 / img_width
        y = y1 / img_height
        w = (x2 - x1) / img_width
        h = (y2 - y1) / img_height
        sam3_boxes.append([x, y, w, h])
    return sam3_boxes


def load_yolo_detections(video_path: str, model_path: str, frame_idx: int = 0, conf_thresh: float = 0.3):
    """
    Load YOLO detections for the first frame (for initialization)
    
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


def visualize_tracking_results(frame: np.ndarray, outputs: Dict, frame_idx: int) -> np.ndarray:
    """
    Visualize SAM 3 tracking results on a frame
    
    Args:
        frame: Input frame (BGR)
        outputs: SAM 3 outputs dict (format may vary)
        frame_idx: Current frame index
    
    Returns:
        Visualized frame
    """
    vis_frame = frame.copy()
    h, w = vis_frame.shape[:2]
    
    # SAM 3 outputs format: may have 'masks', 'obj_ids', etc.
    # Handle different output formats
    if isinstance(outputs, dict):
        # Try to extract masks and obj_ids
        masks = outputs.get('masks', [])
        obj_ids = outputs.get('obj_ids', [])
        
        if len(masks) == 0:
            # Try alternative format
            if 'masklets' in outputs:
                masks = outputs['masklets']
            elif 'segmentation' in outputs:
                masks = [outputs['segmentation']]
        
        if len(obj_ids) == 0 and len(masks) > 0:
            obj_ids = list(range(len(masks)))
    else:
        # If outputs is not a dict, skip visualization
        return vis_frame
    
    if len(masks) == 0:
        return vis_frame
    
    # Color palette for different fish
    colors = [
        (0, 255, 0),    # Green
        (255, 0, 0),    # Blue
        (0, 0, 255),    # Red
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
    ]
    
    for i, (mask, obj_id) in enumerate(zip(masks, obj_ids)):
        color = colors[obj_id % len(colors)]
        
        # Convert mask to boolean
        if isinstance(mask, torch.Tensor):
            if mask.dim() > 2:
                mask = mask[0]  # Take first if batched
            mask_bool = mask.cpu().numpy() > 0.0
        else:
            mask_bool = np.array(mask) > 0.0
        
        # Ensure mask matches frame size
        if mask_bool.shape[:2] != (h, w):
            mask_bool = cv2.resize(mask_bool.astype(np.uint8), (w, h)) > 0
        
        # Draw mask overlay
        mask_colored = np.zeros_like(vis_frame)
        mask_colored[mask_bool] = color
        vis_frame = cv2.addWeighted(vis_frame, 0.7, mask_colored, 0.3, 0)
        
        # Draw bounding box from mask
        if np.any(mask_bool):
            y_coords, x_coords = np.where(mask_bool)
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
        segment_start_idx: Starting index for frame filenames (usually 0 for each segment)
    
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
    num_fish: int,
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
    # Start session for this segment
    response = predictor.handle_request(
        request=dict(
            type="start_session",
            resource_path=frames_dir,
        )
    )
    session_id = response["session_id"]
    
    # Initialize prompts on first frame of segment
    # For first segment, use provided initialization
    # For subsequent segments, use text prompt (SAM 3 will detect objects automatically)
    if segment_idx == 0:
        # First segment: use provided initialization method
        if use_yolo_init and init_boxes is not None:
            # Use YOLO boxes
            for i, box in enumerate(init_boxes[:num_fish]):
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
            # Use text prompt
            predictor.handle_request(
                request=dict(
                    type="add_prompt",
                    session_id=session_id,
                    frame_index=0,
                    text=text_prompt,
                )
            )
    else:
        # Subsequent segments: use text prompt to detect objects
        # Note: IDs may not match across segments, but tracking within each segment should work
        predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=0,
                text=text_prompt,
            )
        )
    
    # Propagate tracking
    outputs_per_frame = {}
    for response in predictor.handle_stream_request(
        request=dict(
            type="propagate_in_video",
            session_id=session_id,
        )
    ):
        frame_idx = response["frame_index"]
        outputs = response["outputs"]
        
        # Move outputs to CPU to save GPU memory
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
        
        # Map to global frame index
        global_frame_idx = segment_start_frame + frame_idx
        outputs_per_frame[global_frame_idx] = outputs
    
    # Close session
    predictor.handle_request(
        request=dict(
            type="close_session",
            session_id=session_id,
        )
    )
    
    # Clear GPU cache after each segment
    torch.cuda.empty_cache()
    gc.collect()
    
    return outputs_per_frame


def track_fish_with_sam3(
    video_path: str,
    output_path: str,
    num_fish: int = 4,
    init_method: str = "text",  # "text" or "yolo"
    yolo_model_path: Optional[str] = None,
    text_prompt: str = "black fish",
    conf_thresh: float = 0.3,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    save_video: bool = True,
    save_trajectories: bool = True,
    segment_frames: int = 500,  # Frames per segment
):
    """
    Track fish in video using SAM 3 with segmented processing
    
    Args:
        video_path: Path to input video
        output_path: Path to save output video
        num_fish: Number of fish to track (fixed)
        init_method: "text" for text prompts, "yolo" for YOLO box initialization
        yolo_model_path: Path to YOLO model (required if init_method="yolo")
        text_prompt: Text prompt for SAM 3 (e.g., "black fish")
        conf_thresh: Confidence threshold for YOLO
        start_frame: Starting frame index
        end_frame: Ending frame index (None for all frames)
        save_video: Whether to save output video
        save_trajectories: Whether to save trajectory data
        segment_frames: Number of frames per segment (default: 500)
    """
    print("=" * 60)
    print("SAM 3 Fish Tracking (Segmented Processing)")
    print("=" * 60)
    print(f"Video: {video_path}")
    print(f"Number of fish: {num_fish}")
    print(f"Initialization method: {init_method}")
    print(f"Text prompt: {text_prompt}")
    print(f"Segment size: {segment_frames} frames")
    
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
    num_segments = (frames_to_process + segment_frames - 1) // segment_frames
    
    print(f"\nVideo info: {total_frames} frames, {fps:.2f} FPS, {width}x{height}")
    print(f"Processing: frames {start_frame} to {end_frame} ({frames_to_process} frames)")
    print(f"Will process in {num_segments} segment(s) of ~{segment_frames} frames each")
    
    # Prepare YOLO initialization boxes if needed
    init_boxes = None
    if init_method == "yolo" and yolo_model_path:
        print(f"\n[1/{4+num_segments}] Preparing YOLO initialization...")
        yolo_boxes = load_yolo_detections(video_path, yolo_model_path, start_frame, conf_thresh)
        
        if len(yolo_boxes) == 0:
            print("  Warning: No YOLO detections found, falling back to text prompts")
            init_method = "text"
        else:
            sam3_boxes = yolo_to_sam3_boxes(yolo_boxes[:num_fish], width, height)
            init_boxes = sam3_boxes[:num_fish]
            print(f"  Found {len(init_boxes)} detections for initialization")
    
    # Build SAM 3 video predictor (once, reuse for all segments)
    print(f"\n[2/{4+num_segments}] Building SAM 3 video predictor...")
    print(f"  Note: SAM 3 model is large (~10GB GPU memory). Processing will be done in segments.")
    
    # Check available GPU memory
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Total GPU memory: {total_memory:.2f} GB")
        
        # Warn if segment size might be too large
        estimated_memory_per_frame = 0.05  # Rough estimate: ~50MB per frame
        estimated_memory = estimated_memory_per_frame * segment_frames + 10  # 10GB for model
        if estimated_memory > total_memory * 0.9:
            print(f"  ⚠ Warning: Estimated memory usage ({estimated_memory:.1f} GB) may exceed GPU capacity")
            print(f"  Consider reducing --segment-frames (current: {segment_frames})")
    
    predictor = build_sam3_video_predictor(gpus_to_use=[torch.cuda.current_device()])
    
    # Clear cache after model loading
    torch.cuda.empty_cache()
    
    # Process segments
    all_outputs_per_frame = {}
    temp_dirs = []
    
    print(f"\n[3/{4+num_segments}] Processing {num_segments} segment(s)...")
    for seg_idx in range(num_segments):
        seg_start = start_frame + seg_idx * segment_frames
        seg_end = min(seg_start + segment_frames, end_frame)
        seg_frames = seg_end - seg_start
        
        print(f"\n  Segment {seg_idx + 1}/{num_segments}: frames {seg_start} to {seg_end} ({seg_frames} frames)")
        
        # Extract frames for this segment
        temp_dir = tempfile.mkdtemp(prefix=f"sam3_seg_{seg_idx}_")
        temp_dirs.append(temp_dir)
        
        print(f"    Extracting frames to: {temp_dir}")
        extracted_count = extract_frames_segment(video_path, temp_dir, seg_start, seg_end, 0)
        print(f"    Extracted {extracted_count} frames")
        
        # Process segment
        print(f"    Processing with SAM 3...")
        segment_outputs = process_segment(
            predictor=predictor,
            frames_dir=temp_dir,
            segment_idx=seg_idx,
            num_fish=num_fish,
            init_method=init_method,
            yolo_model_path=yolo_model_path,
            text_prompt=text_prompt,
            conf_thresh=conf_thresh,
            segment_start_frame=seg_start,
            use_yolo_init=(seg_idx == 0 and init_boxes is not None),
            init_boxes=init_boxes,
        )
        
        all_outputs_per_frame.update(segment_outputs)
        print(f"    Processed {len(segment_outputs)} frames")
        
        # Clean up temp directory
        print(f"    Cleaning up temporary files...")
        shutil.rmtree(temp_dir)
        temp_dirs.remove(temp_dir)
        
        # Force GPU memory cleanup between segments
        torch.cuda.empty_cache()
        gc.collect()
        
        # Print GPU memory status
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"    GPU memory: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")
    
    print(f"\n  Total frames processed: {len(all_outputs_per_frame)}")
    
    # Save results
    print(f"\n[4/{4+num_segments}] Saving results...")
    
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
            
            if frame_idx in all_outputs_per_frame:
                frame = visualize_tracking_results(frame, all_outputs_per_frame[frame_idx], frame_idx)
            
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
        
        # Convert outputs to trajectory format
        trajectories = {}
        for frame_idx, outputs in all_outputs_per_frame.items():
            if not isinstance(outputs, dict):
                continue
            
            masks = outputs.get('masks', [])
            obj_ids = outputs.get('obj_ids', [])
            
            if len(masks) == 0:
                continue
            
            if len(obj_ids) == 0:
                obj_ids = list(range(len(masks)))
            
            for mask, obj_id in zip(masks, obj_ids):
                if obj_id not in trajectories:
                    trajectories[obj_id] = []
                
                # Extract bbox from mask
                if isinstance(mask, torch.Tensor):
                    if mask.dim() > 2:
                        mask = mask[0]
                    mask_bool = mask.cpu().numpy() > 0.0
                else:
                    mask_bool = np.array(mask) > 0.0
                
                if np.any(mask_bool):
                    y_coords, x_coords = np.where(mask_bool)
                    if len(x_coords) > 0 and len(y_coords) > 0:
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


def main():
    parser = argparse.ArgumentParser(
        description="Track fish in video using SAM 3",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument('--video', default='4_fish/0_3min.mp4',
                       help='Input video path')
    parser.add_argument('--output', default='outputs/sam3_test.mp4',
                       help='Output video path')
    parser.add_argument('--num-fish', type=int, default=4,
                       help='Number of fish to track (default: 4)')
    parser.add_argument('--init-method', type=str, default='text',
                       choices=['text', 'yolo'],
                       help='Initialization method: text prompt or YOLO detection')
    parser.add_argument('--yolo-model', type=str, default='yolo_finetune/runs/train/yolo_occlusion_v10x/weights/best.pt',
                       help='Path to YOLO model (required if --init-method=yolo)')
    parser.add_argument('--text-prompt', type=str, default='black fish',
                       help='Text prompt for SAM 3 (default: "black fish")')
    parser.add_argument('--conf-thresh', type=float, default=0.3,
                       help='YOLO confidence threshold (default: 0.3)')
    parser.add_argument('--start-frame', type=int, default=0,
                       help='Starting frame index (default: 0)')
    parser.add_argument('--end-frame', type=int, default=1000,
                       help='Ending frame index (default: all frames)')
    parser.add_argument('--no-video', action='store_true',
                       help='Do not save output video')
    parser.add_argument('--no-trajectories', action='store_true',
                       help='Do not save trajectory files')
    parser.add_argument('--segment-frames', type=int, default=100,
                       help='Number of frames per segment (default: 100). '
                            'Reduce if running out of memory. '
                            'SAM 3 is memory-intensive, even 100 frames may require ~15GB GPU memory.')
    
    args = parser.parse_args()
    
    if args.init_method == 'yolo' and args.yolo_model is None:
        parser.error("--yolo-model is required when --init-method=yolo")
    
    track_fish_with_sam3(
        video_path=args.video,
        output_path=args.output,
        num_fish=args.num_fish,
        init_method=args.init_method,
        yolo_model_path=args.yolo_model,
        text_prompt=args.text_prompt,
        conf_thresh=args.conf_thresh,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        save_video=not args.no_video,
        save_trajectories=not args.no_trajectories,
        segment_frames=args.segment_frames,
    )


if __name__ == "__main__":
    main()

