#!/usr/bin/env python3
"""
SAM 3 Fish Tracking - Hugging Face Transformers API Version

This script uses Hugging Face transformers library's SAM 3 API, which provides:
- Cleaner, more Pythonic API
- Better memory management (potentially)
- Streaming video inference support
- Multi-object tracking built-in

Differences from official API:
1. Uses transformers library instead of direct model_builder
2. More high-level, easier to use
3. Better integration with Hugging Face ecosystem
4. May have different memory characteristics

Requirements:
    pip install transformers accelerate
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

try:
    from transformers import Sam3TrackerVideoModel, Sam3TrackerVideoProcessor
    from transformers.video_utils import load_video
    from accelerate import Accelerator
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers library not installed.")
    print("Install with: pip install transformers accelerate")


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


def load_video_frames_cv2(video_path: str, start_frame: int = 0, end_frame: Optional[int] = None) -> List[np.ndarray]:
    """
    Load video frames using OpenCV (for local video files)
    
    Returns:
        List of frames as numpy arrays (RGB format)
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    frames = []
    frame_idx = start_frame
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if end_frame is not None and frame_idx >= end_frame:
            break
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
        frame_idx += 1
    
    cap.release()
    return frames


def visualize_tracking_results(frame: np.ndarray, masks: Dict[int, np.ndarray], frame_idx: int) -> np.ndarray:
    """
    Visualize SAM 3 tracking results on a frame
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
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()
        mask = mask > 0.0
        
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


def track_fish_with_sam3_hf(
    video_path: str,
    output_path: str,
    num_fish: int = 4,
    init_method: str = "yolo",
    yolo_model_path: Optional[str] = None,
    conf_thresh: float = 0.3,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    save_video: bool = True,
    save_trajectories: bool = True,
    use_streaming: bool = False,
    segment_frames: Optional[int] = None,
):
    """
    Track fish in video using SAM 3 via Hugging Face transformers API
    
    Args:
        video_path: Path to input video
        output_path: Path to save output video
        num_fish: Number of fish to track (fixed)
        init_method: "yolo" for YOLO detection
        yolo_model_path: Path to YOLO model
        conf_thresh: Confidence threshold for YOLO
        start_frame: Starting frame index
        end_frame: Ending frame index (None for all frames)
        save_video: Whether to save output video
        save_trajectories: Whether to save trajectory data
        use_streaming: Use streaming inference (process frames one by one)
        segment_frames: Process video in segments (None = process all at once)
    """
    if not TRANSFORMERS_AVAILABLE:
        raise ImportError(
            "transformers library is required. Install with: pip install transformers accelerate"
        )
    
    print("=" * 60)
    print("SAM 3 Fish Tracking (Hugging Face Transformers API)")
    print("=" * 60)
    print(f"Video: {video_path}")
    print(f"Number of fish: {num_fish}")
    print(f"Initialization method: {init_method}")
    print(f"Streaming mode: {use_streaming}")
    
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
    
    # Setup device
    print(f"\n[1/4] Setting up device and loading model...")
    accelerator = Accelerator()
    device = accelerator.device
    print(f"  Using device: {device}")
    
    # Load model and processor
    print(f"  Loading SAM 3 model from Hugging Face...")
    model = Sam3TrackerVideoModel.from_pretrained("facebook/sam3").to(device, dtype=torch.bfloat16)
    processor = Sam3TrackerVideoProcessor.from_pretrained("facebook/sam3")
    
    # Prepare initialization
    print(f"\n[2/4] Preparing initialization on frame {start_frame}...")
    
    init_points = None
    init_obj_ids = None
    
    if init_method == "yolo" and yolo_model_path:
        print("  Using YOLO for initialization...")
        yolo_boxes = load_yolo_detections(video_path, yolo_model_path, start_frame, conf_thresh)
        
        if len(yolo_boxes) == 0:
            print("  Warning: No YOLO detections found")
            return
        else:
            # Convert to point prompts
            points_list = yolo_to_sam3_points(yolo_boxes[:num_fish], width, height)
            init_points = points_list
            init_obj_ids = list(range(min(len(points_list), num_fish)))
            print(f"  Found {len(init_obj_ids)} detections for initialization")
    
    # Process video
    if use_streaming:
        print(f"\n[3/4] Processing video in streaming mode...")
        all_masks = process_video_streaming_hf(
            model=model,
            processor=processor,
            video_path=video_path,
            device=device,
            start_frame=start_frame,
            end_frame=end_frame,
            init_points=init_points,
            init_obj_ids=init_obj_ids,
        )
    else:
        print(f"\n[3/4] Processing video in batch mode...")
        if segment_frames is None or segment_frames >= frames_to_process:
            # Process entire video
            all_masks = process_video_batch_hf(
                model=model,
                processor=processor,
                video_path=video_path,
                device=device,
                start_frame=start_frame,
                end_frame=end_frame,
                init_points=init_points,
                init_obj_ids=init_obj_ids,
            )
        else:
            # Process in segments
            num_segments = (frames_to_process + segment_frames - 1) // segment_frames
            print(f"  Processing in {num_segments} segment(s) of {segment_frames} frames...")
            
            all_masks = {}
            for seg_idx in range(num_segments):
                seg_start = start_frame + seg_idx * segment_frames
                seg_end = min(seg_start + segment_frames, end_frame)
                
                print(f"\n  Segment {seg_idx + 1}/{num_segments}: frames {seg_start} to {seg_end}")
                
                # For first segment, use initialization; for others, use points from last frame
                if seg_idx == 0:
                    seg_init_points = init_points
                    seg_init_obj_ids = init_obj_ids
                else:
                    # Get masks from last frame of previous segment as initialization
                    last_frame_idx = seg_start - 1
                    seg_init_points = []
                    seg_init_obj_ids = []
                    for obj_id, frame_masks in all_masks.items():
                        if last_frame_idx in frame_masks:
                            mask = frame_masks[last_frame_idx]
                            if isinstance(mask, torch.Tensor):
                                mask = mask.cpu().numpy()
                            if np.any(mask > 0.0):
                                y_coords, x_coords = np.where(mask > 0.0)
                                center_x = int(x_coords.mean())
                                center_y = int(y_coords.mean())
                                seg_init_points.append([[[center_x, center_y]]])
                                seg_init_obj_ids.append(obj_id)
                
                segment_masks = process_video_batch_hf(
                    model=model,
                    processor=processor,
                    video_path=video_path,
                    device=device,
                    start_frame=seg_start,
                    end_frame=seg_end,
                    init_points=seg_init_points,
                    init_obj_ids=seg_init_obj_ids,
                )
                
                # Merge segment results
                for obj_id, frame_masks in segment_masks.items():
                    if obj_id not in all_masks:
                        all_masks[obj_id] = {}
                    all_masks[obj_id].update(frame_masks)
                
                # Clear GPU cache between segments
                torch.cuda.empty_cache()
                gc.collect()
    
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
                    mask = masks_dict[frame_idx]
                    if isinstance(mask, torch.Tensor):
                        mask = mask.cpu().numpy()
                    frame_masks[obj_id] = mask
            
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
                if isinstance(mask, torch.Tensor):
                    mask = mask.cpu().numpy()
                mask_bool = mask > 0.0
                
                if np.any(mask_bool):
                    y_coords, x_coords = np.where(mask_bool)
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


def process_video_batch_hf(
    model,
    processor,
    video_path: str,
    device,
    start_frame: int,
    end_frame: int,
    init_points: Optional[List],
    init_obj_ids: Optional[List[int]],
) -> Dict[int, Dict[int, np.ndarray]]:
    """
    Process video segment using Hugging Face transformers API (batch mode)
    """
    # Load video frames
    print(f"    Loading video frames...")
    video_frames = load_video_frames_cv2(video_path, start_frame, end_frame)
    
    if len(video_frames) == 0:
        return {}
    
    # Initialize video inference session
    print(f"    Initializing inference session...")
    inference_session = processor.init_video_session(
        video=video_frames,
        inference_device=device,
        dtype=torch.bfloat16,
    )
    
    # Add initialization points on first frame
    if init_points is not None and init_obj_ids is not None:
        print(f"    Adding initialization points for {len(init_obj_ids)} objects...")
        # Combine all points into batched format
        batched_points = []
        batched_labels = []
        for points in init_points:
            batched_points.extend(points[0])  # Flatten [[[x, y]]] to [[x, y]]
            batched_labels.append(1)
        
        # Group points by object
        input_points = []
        input_labels = []
        point_idx = 0
        for obj_id, points in zip(init_obj_ids, init_points):
            obj_points = points[0]  # [[x, y]]
            input_points.append(obj_points)
            input_labels.append([1] * len(obj_points))
        
        processor.add_inputs_to_inference_session(
            inference_session=inference_session,
            frame_idx=0,
            obj_ids=init_obj_ids,
            input_points=[input_points],  # Batched format: [[points_for_obj1, points_for_obj2, ...]]
            input_labels=[input_labels],
        )
    
    # Propagate through video
    print(f"    Propagating tracking...")
    all_masks = {}
    
    for sam3_output in tqdm(
        model.propagate_in_video_iterator(inference_session),
        total=len(video_frames),
        desc="Tracking"
    ):
        frame_idx = sam3_output.frame_idx
        global_frame_idx = start_frame + frame_idx
        
        # Post-process masks
        video_res_masks = processor.post_process_masks(
            [sam3_output.pred_masks],
            original_sizes=[[inference_session.video_height, inference_session.video_width]],
            binarize=False
        )[0]
        
        # Store masks for each object
        for i, obj_id in enumerate(inference_session.obj_ids):
            if obj_id not in all_masks:
                all_masks[obj_id] = {}
            all_masks[obj_id][global_frame_idx] = video_res_masks[i]
    
    # Clear GPU cache
    torch.cuda.empty_cache()
    gc.collect()
    
    return all_masks


def process_video_streaming_hf(
    model,
    processor,
    video_path: str,
    device,
    start_frame: int,
    end_frame: int,
    init_points: Optional[List],
    init_obj_ids: Optional[List[int]],
) -> Dict[int, Dict[int, np.ndarray]]:
    """
    Process video using Hugging Face transformers API (streaming mode - real-time)
    This processes frames one by one, which is more memory-efficient
    """
    # Initialize session for streaming (without loading all frames)
    print(f"    Initializing streaming session...")
    inference_session = processor.init_video_session(
        inference_device=device,
        dtype=torch.bfloat16,
    )
    
    # Load video frames one by one
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    all_masks = {}
    frame_idx_global = start_frame
    
    print(f"    Processing frames one by one...")
    while frame_idx_global < end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame
        inputs = processor(images=frame_rgb, device=device, return_tensors="pt")
        
        # Add initialization on first frame
        if frame_idx_global == start_frame and init_points is not None and init_obj_ids is not None:
            print(f"    Adding initialization points on frame {frame_idx_global}...")
            input_points = []
            input_labels = []
            for points in init_points:
                input_points.append(points[0])  # [[x, y]]
                input_labels.append([1] * len(points[0]))
            
            processor.add_inputs_to_inference_session(
                inference_session=inference_session,
                frame_idx=0,
                obj_ids=init_obj_ids,
                input_points=[input_points],
                input_labels=[input_labels],
                original_size=inputs.original_sizes[0],
            )
        
        # Process current frame
        sam3_output = model(
            inference_session=inference_session,
            frame=inputs.pixel_values[0]
        )
        
        # Post-process masks
        video_res_masks = processor.post_process_masks(
            [sam3_output.pred_masks],
            original_sizes=inputs.original_sizes,
            binarize=False
        )[0]
        
        # Store masks
        for i, obj_id in enumerate(inference_session.obj_ids):
            if obj_id not in all_masks:
                all_masks[obj_id] = {}
            all_masks[obj_id][frame_idx_global] = video_res_masks[i]
        
        frame_idx_global += 1
        
        if (frame_idx_global - start_frame) % 100 == 0:
            print(f"      Processed {frame_idx_global - start_frame} frames...")
    
    cap.release()
    
    # Clear GPU cache
    torch.cuda.empty_cache()
    gc.collect()
    
    return all_masks


def main():
    parser = argparse.ArgumentParser(
        description="Track fish in video using SAM 3 (Hugging Face Transformers API)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument('--video', default='4_fish/0_3min.mp4',
                       help='Input video path')
    parser.add_argument('--output', default='outputs/sam3_hf_test.mp4',
                       help='Output video path')
    parser.add_argument('--num-fish', type=int, default=4,
                       help='Number of fish to track (default: 4)')
    parser.add_argument('--init-method', type=str, default='yolo',
                       choices=['yolo'],
                       help='Initialization method: yolo detection')
    parser.add_argument('--yolo-model', type=str, default='yolo_finetune/runs/train/yolo_occlusion_v10x/weights/best.pt',
                       help='Path to YOLO model')
    parser.add_argument('--conf-thresh', type=float, default=0.3,
                       help='YOLO confidence threshold (default: 0.3)')
    parser.add_argument('--start-frame', type=int, default=0,
                       help='Starting frame index (default: 0)')
    parser.add_argument('--end-frame', type=int, default=500,
                       help='Ending frame index (default: 1000)')
    parser.add_argument('--no-video', action='store_true',
                       help='Do not save output video')
    parser.add_argument('--no-trajectories', action='store_true',
                       help='Do not save trajectory files')
    parser.add_argument('--streaming', action='store_true',
                       help='Use streaming inference (process frames one by one, more memory-efficient)')
    parser.add_argument('--segment-frames', type=int, default=None,
                       help='Process video in segments of this many frames (None = process all at once, only for batch mode)')
    
    args = parser.parse_args()
    
    if not TRANSFORMERS_AVAILABLE:
        parser.error("transformers library is required. Install with: pip install transformers accelerate")
    
    track_fish_with_sam3_hf(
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
        use_streaming=args.streaming,
        segment_frames=args.segment_frames,
    )


if __name__ == "__main__":
    main()

