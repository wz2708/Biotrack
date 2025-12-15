#!/usr/bin/env python3
"""
YOLO Tracking - Single video and batch processing for fish tracking.

Supports three simple fixed tracker variants:
1. basic: SimpleFixedTrackerBasic - Minimal version (best performance, recommended)
2. original: SimpleFixedTracker - Original version with trainable ReID support
3. advanced: SimpleFixedTrackerAdvanced - Full-featured version with many optional switches

Output format matches SAM2: frame_id,seg_id,obj_id,x,y,w,h,mask_area
"""

import argparse
import csv
import os
import os.path as osp
import yaml
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import cv2
import numpy as np
from tqdm import tqdm

from utils.yolo_detector import YOLODetector
from tracking import (
    SimpleFixedTracker,
    SimpleFixedTrackerBasic,
    SimpleFixedTrackerAdvanced
)
from utils.video_io import VideoReader, VideoWriter
from utils.visualization import Visualizer

# Optional ReID import
try:
    from utils.trainable_reid import TrainableReIDExtractor
    REID_AVAILABLE = True
except ImportError:
    REID_AVAILABLE = False
    TrainableReIDExtractor = None


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    if not osp.exists(config_path):
        return {}
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config or {}


def calculate_mask_area(bbox: np.ndarray, frame: np.ndarray) -> float:
    """
    Calculate mask area (number of black pixels) within bbox.
    This matches the YOLO data generation filtering method.
    
    Args:
        bbox: Bounding box [x1, y1, x2, y2]
        frame: Original frame (BGR)
        
    Returns:
        Number of black pixels in bbox
    """
    if frame is None:
        return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])  # Fallback to bbox area
    
    x1, y1, x2, y2 = map(int, bbox)
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(frame.shape[1], x2)
    y2 = min(frame.shape[0], y2)
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    # Extract bbox region
    bbox_region = frame[y1:y2, x1:x2]
    
    # Convert to grayscale
    gray = cv2.cvtColor(bbox_region, cv2.COLOR_BGR2GRAY) if len(bbox_region.shape) == 3 else bbox_region
    
    # Count black pixels (threshold < 50)
    black_pixels = np.sum(gray < 50)
    
    return float(black_pixels)


def process_single_video(
    video_path: str,
    detector: YOLODetector,
    tracker,
    visualizer: Visualizer,
    output_dir: str,
    seg_id: int = 0,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    save_video: bool = True,
    save_csv: bool = True,
    display: bool = False,
    display_scale: float = 0.5
) -> Tuple[str, str]:
    """
    Process a single video file.
    
    Args:
        video_path: Path to input video
        detector: YOLO detector instance
        tracker: Tracker instance
        visualizer: Visualizer instance
        output_dir: Output directory
        seg_id: Segment ID (for batch processing)
        start_frame: Starting frame index
        end_frame: Ending frame index (None for entire video)
        save_video: Whether to save output video
        save_csv: Whether to save CSV results
        display: Whether to display results
        display_scale: Display window scale
        
    Returns:
        Tuple of (csv_path, video_path) if saved, else (None, None)
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get video name
    video_name = Path(video_path).stem
    
    # Initialize video reader
    reader = VideoReader(video_path, start_frame, end_frame)
    
    # Initialize video writer
    writer = None
    if save_video:
        output_video_path = osp.join(output_dir, f"advanced_yolo_tracking_{video_name}.mp4")
        writer = VideoWriter(
            output_video_path,
            reader.fps,
            reader.width,
            reader.height
        )
    
    # Initialize CSV writer
    csv_path = None
    csv_writer = None
    csv_file = None
    if save_csv:
        csv_path = osp.join(output_dir, f"advanced_yolo_tracking_{video_name}.csv")
        csv_file = open(csv_path, 'w', newline='')
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame_id", "seg_id", "obj_id", "x", "y", "w", "h", "mask_area"])
    
    # Reset tracker
    tracker.reset()
    visualizer.reset_history()
    
    # Process frames
    for frame_id, frame in tqdm(reader, desc=f"Processing {video_name}"):
        # Detect
        detections = detector.detect(frame)
        
        # Track (pass frame for mask area calculation - all three trackers support this)
        tracks = tracker.update(detections, frame_id, frame=frame)
        
        # Visualize
        vis_frame = visualizer.draw_tracks(frame, tracks, detections=None)
        vis_frame = visualizer.draw_info(vis_frame, frame_id, None, len(tracks))
        
        # Save video
        if writer is not None:
            writer.write(vis_frame)
        
        # Save CSV (SAM2 format: frame_id,seg_id,obj_id,x,y,w,h,mask_area)
        if csv_writer is not None:
            for track in tracks:
                bbox = track['bbox']
                obj_id = track['track_id']
                x, y = int(bbox[0]), int(bbox[1])
                w, h = int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])
                
                # Calculate mask area
                mask_area = calculate_mask_area(bbox, frame)
                
                csv_writer.writerow([frame_id, seg_id, obj_id, x, y, w, h, int(mask_area)])
        
        # Display
        if display:
            display_frame = cv2.resize(vis_frame, None, fx=display_scale, fy=display_scale)
            cv2.imshow('YOLO Tracking', display_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
    
    # Cleanup
    reader.release()
    if writer is not None:
        writer.release()
    if csv_file is not None:
        csv_file.close()
    if display:
        cv2.destroyAllWindows()
    
    return csv_path, output_video_path if save_video else None


def process_batch(
    video_root: str,
    detector: YOLODetector,
    tracker,
    visualizer: Visualizer,
    output_root: str,
    pattern: str = "segment_*.mp4",
    save_video: bool = True,
    save_csv: bool = True
) -> List[Tuple[str, str]]:
    """
    Process multiple videos in batch (e.g., all segments in 4_fish_data).
    
    Args:
        video_root: Root directory containing video files
        detector: YOLO detector instance
        tracker: Tracker instance
        visualizer: Visualizer instance
        output_root: Root output directory
        pattern: Glob pattern for video files
        save_video: Whether to save output videos
        save_csv: Whether to save CSV results
        
    Returns:
        List of (csv_path, video_path) tuples
    """
    video_root = Path(video_root)
    video_files = sorted(video_root.glob(pattern))
    
    if len(video_files) == 0:
        print(f"No videos found matching pattern: {pattern} in {video_root}")
        return []
    
    print(f"Found {len(video_files)} videos to process")
    
    results = []
    for idx, video_path in enumerate(video_files):
        # Extract segment ID from filename (e.g., segment_0001 -> 1)
        seg_name = video_path.stem
        try:
            seg_id = int(seg_name.split('_')[-1])
        except:
            seg_id = idx
        
        # Create output directory for this segment
        output_dir = osp.join(output_root, seg_name)
        
        print(f"\n[{idx+1}/{len(video_files)}] Processing: {video_path.name}")
        
        csv_path, video_path_out = process_single_video(
            str(video_path),
            detector,
            tracker,
            visualizer,
            output_dir,
            seg_id=seg_id,
            save_video=save_video,
            save_csv=save_csv,
            display=False
        )
        
        results.append((csv_path, video_path_out))
    
    return results


def create_tracker(tracker_type: str, num_tracks: int, config: dict, reid_model_path: Optional[str] = None) -> object:
    """
    Create tracker instance based on type.
    
    Args:
        tracker_type: 'basic', 'original', or 'advanced'
        num_tracks: Fixed number of tracks
        config: Configuration dictionary
        reid_model_path: Optional path to trained ReID model (for 'original' tracker)
    """
    tracker_config = config.get('tracker', {})
    reid_config = config.get('reid', {})
    
    # Common parameters
    common_params = {
        'num_tracks': num_tracks,
        'high_conf_thresh': tracker_config.get('high_conf_thresh', 0.3),
        'low_conf_thresh': tracker_config.get('low_conf_thresh', 0.1),
        'match_thresh_high': tracker_config.get('match_thresh_high', 0.7),
        'match_thresh_low': tracker_config.get('match_thresh_low', 0.1),
        'max_distance': tracker_config.get('max_distance', 50.0),
        'area_weight': tracker_config.get('area_weight', 0.6),
        'area_tolerance': tracker_config.get('area_tolerance', 0.4),
    }
    
    if tracker_type == 'basic':
        # Minimal version - best performance, no extra features
        return SimpleFixedTrackerBasic(**common_params)
    
    elif tracker_type == 'original':
        # Original version with trainable ReID support
        reid_model = reid_model_path or reid_config.get('model_path')
        enable_reid = reid_config.get('enable', False) and reid_model is not None
        
        if enable_reid and not REID_AVAILABLE:
            print("Warning: ReID requested but trainable_reid module not available. Disabling ReID.")
            enable_reid = False
        
        return SimpleFixedTracker(
            enable_trainable_reid=enable_reid,
            reid_model_path=reid_model,
            reid_weight=reid_config.get('weight', 0.2) if enable_reid else 0.0,
            **common_params
        )
    
    elif tracker_type == 'advanced':
        # Full-featured version with many optional switches
        advanced_params = {
            **common_params,
            'enable_reid': reid_config.get('enable_color_hist', False),  # Color histogram ReID
            'reid_weight': reid_config.get('weight', 0.2) if reid_config.get('enable_color_hist', False) else 0.0,
            'enable_id_lock': tracker_config.get('enable_id_lock', False),
            'lock_after_hits': tracker_config.get('lock_after_hits', 3),
            'enable_spatial_constraint': tracker_config.get('enable_spatial_constraint', False),
            'enable_det_dedup': tracker_config.get('enable_det_dedup', False),
            'enable_overlap_separation': tracker_config.get('enable_overlap_separation', False),
        }
        return SimpleFixedTrackerAdvanced(**advanced_params)
    
    else:
        raise ValueError(f"Unknown tracker type: {tracker_type}. Choose from: basic, original, advanced")


def main():
    parser = argparse.ArgumentParser(
        description="YOLO Tracking - Single video and batch processing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Single video (basic tracker, recommended):
    python run_tracking.py --video 4_fish_data/segment_0001/segment_0001.mp4 --model yolo_finetune/runs/train/yolo_occlusion_v10x/weights/best.pt
  
  Batch processing (all segments):
    python run_tracking.py --batch --video-root 4_fish_data --model yolo_finetune/runs/train/yolo_occlusion_v10x/weights/best.pt --output-root results
  
  With ReID (original tracker):
    python run_tracking.py --video input.mp4 --tracker-type original --reid-model reID_finetune/runs/train/reid_model/best_model.pth --enable-reid
  
  With config file:
    python run_tracking.py --video input.mp4 --config yolo_tracking/tracker_config.yaml
        """
    )
    
    # Input options
    parser.add_argument('--video', type=str, default="4_fish_data/segment_0001/segment_0001.mp4",
                       help='Input video path (for single video processing)')
    parser.add_argument('--batch', action='store_true',
                       help='Enable batch processing mode')
    parser.add_argument('--video-root', type=str, default='4_fish_data',
                       help='Root directory for batch processing (relative to main directory)')
    parser.add_argument('--pattern', type=str, default='segment_*/segment_*.mp4',
                       help='Glob pattern for batch processing')
    
    # Model and config
    parser.add_argument('--model', type=str, default='yolo_finetune/runs/train/yolo_occlusion_v10x/weights/best.pt',
                       help='YOLO model path (.pt file, relative to main directory)')
    parser.add_argument('--config', type=str, default='yolo_tracking/configs/tracker_config.yaml',
                       help='Configuration file path (relative to main directory)')
    
    # Tracker options
    parser.add_argument('--tracker-type', type=str, default='advanced',
                       choices=['basic', 'original', 'advanced'],
                       help='Tracker type: basic (recommended, best performance), original (with ReID), advanced (full-featured)')
    parser.add_argument('--num-tracks', type=int, default=4,
                       help='Fixed number of tracks')
    
    # ReID options
    parser.add_argument('--reid-model', type=str, default="reID_finetune/runs/train/reid_model/best_model.pth",
                       help='Path to trained ReID model (for original tracker type)')
    parser.add_argument('--enable-reid', action='store_true',
                       help='Enable ReID features (requires --reid-model for original tracker)')
    
    # Output options
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Output directory for single video (default: results/segment_XXXX)')
    parser.add_argument('--output-root', type=str, default='results',
                       help='Root output directory for batch processing (relative to main directory)')
    parser.add_argument('--no-video', action='store_true',
                       help='Do not save output video')
    parser.add_argument('--no-csv', action='store_true',
                       help='Do not save CSV results')
    
    # Processing options
    parser.add_argument('--start-frame', type=int, default=0,
                       help='Starting frame index')
    parser.add_argument('--end-frame', type=int, default=None,
                       help='Ending frame index (None for entire video)')
    parser.add_argument('--conf-thresh', type=float, default=None,
                       help='Detection confidence threshold (overrides config)')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to run on (0, cpu, etc.)')
    parser.add_argument('--display', action='store_true',
                       help='Display tracking results in real-time')
    parser.add_argument('--display-scale', type=float, default=0.5,
                       help='Display window scale factor')
    
    args = parser.parse_args()
    
    # Get main directory (parent of yolo_tracking)
    main_dir = osp.dirname(osp.dirname(osp.abspath(__file__)))
    os.chdir(main_dir)
    
    # Load configuration
    config = load_config(args.config)
    
    # Initialize detector
    detector_config = config.get('detector', {})
    model_path = args.model if args.model else detector_config.get('model_path')
    if not model_path:
        parser.error("Model path must be specified via --model or config file")
    
    print(f"\nInitializing detector...")
    print(f"  Model: {model_path}")
    print(f"  Conf threshold: {args.conf_thresh or detector_config.get('conf_thresh', 0.25)}")
    print(f"  Device: {args.device or detector_config.get('device', '0')}")
    
    detector = YOLODetector(
        model_path=model_path,
        conf_thresh=args.conf_thresh or detector_config.get('conf_thresh', 0.25),
        iou_thresh=detector_config.get('iou_thresh', 0.6),
        imgsz=detector_config.get('imgsz', 832),
        device=args.device or detector_config.get('device', '0')
    )
    
    # Initialize tracker
    print(f"\nInitializing tracker...")
    print(f"  Type: {args.tracker_type}")
    print(f"  Num tracks: {args.num_tracks}")
    
    # ReID configuration
    reid_model_path = args.reid_model
    if args.enable_reid and reid_model_path is None:
        reid_config = config.get('reid', {})
        reid_model_path = reid_config.get('model_path')
    
    if reid_model_path:
        print(f"  ReID model: {reid_model_path}")
    
    tracker = create_tracker(args.tracker_type, args.num_tracks, config, reid_model_path)
    
    # Initialize visualizer
    visualizer_config = config.get('visualizer', {})
    visualizer = Visualizer(
        num_colors=visualizer_config.get('num_colors', 100),
        line_thickness=visualizer_config.get('line_thickness', 2),
        font_scale=visualizer_config.get('font_scale', 0.6),
        show_confidence=visualizer_config.get('show_confidence', True),
        show_track_id=visualizer_config.get('show_track_id', True),
        trail_length=visualizer_config.get('trail_length', 30)
    )
    
    # Process
    print("\n" + "="*60)
    print("Starting tracking...")
    print("="*60)
    
    if args.batch:
        # Batch processing
        results = process_batch(
            video_root=args.video_root,
            detector=detector,
            tracker=tracker,
            visualizer=visualizer,
            output_root=args.output_root,
            pattern=args.pattern,
            save_video=not args.no_video,
            save_csv=not args.no_csv
        )
        print(f"\nBatch processing complete! Processed {len(results)} videos.")
    else:
        # Single video processing
        if not args.video:
            parser.error("--video is required for single video processing")
        
        # Determine output directory
        if args.output_dir is None:
            video_name = Path(args.video).stem
            # Try to extract segment name from path
            if 'segment_' in args.video:
                seg_name = [p for p in Path(args.video).parts if 'segment_' in p][0]
                args.output_dir = osp.join(args.output_root, seg_name)
            else:
                args.output_dir = osp.join(args.output_root, video_name)
        
        # Extract segment ID
        seg_id = 0
        if 'segment_' in args.video:
            try:
                seg_name = [p for p in Path(args.video).parts if 'segment_' in p][0]
                seg_id = int(seg_name.split('_')[-1])
            except:
                pass
        
        csv_path, video_path = process_single_video(
            video_path=args.video,
            detector=detector,
            tracker=tracker,
            visualizer=visualizer,
            output_dir=args.output_dir,
            seg_id=seg_id,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
            save_video=not args.no_video,
            save_csv=not args.no_csv,
            display=args.display,
            display_scale=args.display_scale
        )
        
        print(f"\nTracking complete!")
        if csv_path:
            print(f"  CSV: {csv_path}")
        if video_path:
            print(f"  Video: {video_path}")


if __name__ == '__main__':
    main()
