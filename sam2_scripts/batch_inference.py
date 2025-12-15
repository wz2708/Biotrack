"""
Batch inference script for processing multiple video segments.
Automatically discovers segment directories and runs all three tracking modes.
"""

import argparse
import os
import os.path as osp
import sys
import subprocess
import time
from pathlib import Path
from typing import List, Dict


def find_segment_directories(data_dir: str) -> List[Dict[str, str]]:
    """
    Find all segment directories in the data directory.
    Returns list of dicts with segment info.
    """
    segments = []
    data_path = Path(data_dir)
    
    if not data_path.exists():
        print(f"Error: Data directory does not exist: {data_dir}")
        return segments
    
    for item in sorted(data_path.iterdir()):
        if not item.is_dir():
            continue
        
        if not item.name.startswith("segment_"):
            continue
        
        video_file = None
        txt_file = None
        
        for file in item.iterdir():
            if file.is_file():
                if file.name.endswith(".mp4") and "segment" in file.name:
                    video_file = str(file)
                elif file.name == "bbx.txt":
                    txt_file = str(file)
        
        if video_file and txt_file:
            if not osp.exists(video_file):
                print(f"Warning: Video file not found for {item.name}: {video_file}")
                continue
            if not osp.exists(txt_file):
                print(f"Warning: Bbox file not found for {item.name}: {txt_file}")
                continue
            segments.append({
                "name": item.name,
                "video": video_file,
                "txt": txt_file,
                "output_dir": f"results/{item.name}"
            })
            print(f"Found segment: {item.name}")
        else:
            print(f"Warning: Incomplete segment {item.name} (missing video or bbx.txt)")
    
    return segments


def run_sam2_pure(
    segment: Dict[str, str],
    model_path: str,
    save_video: bool = True,
    segment_size: int = 500
):
    """Run pure SAM2 tracking."""
    # Convert all paths to absolute paths
    video_path = osp.abspath(segment["video"])
    txt_path = osp.abspath(segment["txt"])
    model_path_abs = osp.abspath(model_path)
    
    if not osp.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return False
    if not osp.exists(txt_path):
        print(f"Error: Bbox file not found: {txt_path}")
        return False
    
    output_dir = osp.abspath(segment["output_dir"])
    os.makedirs(output_dir, exist_ok=True)
    
    base_name = segment["name"]
    output_video = osp.join(output_dir, f"sam2_pure_{base_name}.mp4")
    output_csv = osp.join(output_dir, f"sam2_pure_{base_name}.csv")
    
    script_dir = osp.dirname(osp.abspath(__file__))
    project_root = osp.dirname(script_dir)  # Go up one level from sam2_scripts to project root
    
    cmd = [
        sys.executable,
        osp.join(script_dir, "sam2_pure.py"),
        "--video_path", video_path,
        "--txt_path", txt_path,
        "--model_path", model_path_abs,
        "--output_video", output_video,
        "--output_csv", output_csv,
        "--segment_size", str(segment_size)
    ]
    
    if not save_video:
        cmd.append("--no-save_video")
    else:
        cmd.append("--save_video")
    
    print(f"\n{'='*60}")
    print(f"Running SAM2 Pure for {segment['name']}")
    print(f"{'='*60}")
    
    start_time = time.time()
    try:
        result = subprocess.run(
            cmd,
            cwd=project_root,  # Run from project root so relative paths work
            check=True,
            capture_output=False,
            text=True
        )
        elapsed = time.time() - start_time
        print(f"Completed in {elapsed:.2f} seconds")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running SAM2 Pure (exit code {e.returncode})")
        return False
    except Exception as e:
        print(f"Unexpected error running SAM2 Pure: {e}")
        return False


def run_sam2_yolo_inplace(
    segment: Dict[str, str],
    model_path: str,
    yolo_weights: str,
    baseline_frames: int = 10,
    area_tolerance: float = 0.2,
    yolo_imgsz: int = 960,
    yolo_conf: float = 0.25,
    yolo_iou: float = 0.6,
    save_video: bool = True,
    segment_size: int = 500
):
    """Run SAM2 with YOLO in-place correction."""
    # Convert all paths to absolute paths
    video_path = osp.abspath(segment["video"])
    txt_path = osp.abspath(segment["txt"])
    model_path_abs = osp.abspath(model_path)
    yolo_weights_abs = osp.abspath(yolo_weights)
    
    if not osp.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return False
    if not osp.exists(txt_path):
        print(f"Error: Bbox file not found: {txt_path}")
        return False
    if not osp.exists(yolo_weights_abs):
        print(f"Error: YOLO weights file not found: {yolo_weights_abs}")
        return False
    
    output_dir = osp.abspath(segment["output_dir"])
    os.makedirs(output_dir, exist_ok=True)
    
    base_name = segment["name"]
    output_video = osp.join(output_dir, f"sam2_yolo_inplace_{base_name}.mp4")
    output_csv = osp.join(output_dir, f"sam2_yolo_inplace_{base_name}.csv")
    
    script_dir = osp.dirname(osp.abspath(__file__))
    project_root = osp.dirname(script_dir)  # Go up one level from sam2_scripts to project root
    
    cmd = [
        sys.executable,
        osp.join(script_dir, "sam2_yolo_inplace.py"),
        "--video_path", video_path,
        "--txt_path", txt_path,
        "--model_path", model_path_abs,
        "--yolo_weights", yolo_weights_abs,
        "--output_video", output_video,
        "--output_csv", output_csv,
        "--baseline_frames", str(baseline_frames),
        "--area_tolerance", str(area_tolerance),
        "--yolo_imgsz", str(yolo_imgsz),
        "--yolo_conf", str(yolo_conf),
        "--yolo_iou", str(yolo_iou),
        "--segment_size", str(segment_size)
    ]
    
    if not save_video:
        cmd.append("--no-save_video")
    else:
        cmd.append("--save_video")
    
    print(f"\n{'='*60}")
    print(f"Running SAM2 + YOLO Inplace for {segment['name']}")
    print(f"{'='*60}")
    
    start_time = time.time()
    try:
        result = subprocess.run(
            cmd,
            cwd=project_root,  # Run from project root so relative paths work
            check=True,
            capture_output=False,
            text=True
        )
        elapsed = time.time() - start_time
        print(f"Completed in {elapsed:.2f} seconds")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running SAM2 + YOLO Inplace (exit code {e.returncode})")
        return False
    except Exception as e:
        print(f"Unexpected error running SAM2 + YOLO Inplace: {e}")
        return False


def run_sam2_yolo_restart(
    segment: Dict[str, str],
    model_path: str,
    yolo_weights: str,
    baseline_frames: int = 10,
    area_tolerance: float = 0.2,
    yolo_imgsz: int = 960,
    yolo_conf: float = 0.25,
    yolo_iou: float = 0.6,
    save_video: bool = True,
    segment_size: int = 500,
    restart_lookback: int = 5,
    segment_start_iou_threshold: float = 0.5
):
    """Run SAM2 with YOLO restart mechanism."""
    # Convert all paths to absolute paths
    video_path = osp.abspath(segment["video"])
    txt_path = osp.abspath(segment["txt"])
    model_path_abs = osp.abspath(model_path)
    yolo_weights_abs = osp.abspath(yolo_weights)
    
    if not osp.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return False
    if not osp.exists(txt_path):
        print(f"Error: Bbox file not found: {txt_path}")
        return False
    if not osp.exists(yolo_weights_abs):
        print(f"Error: YOLO weights file not found: {yolo_weights_abs}")
        return False
    
    output_dir = osp.abspath(segment["output_dir"])
    os.makedirs(output_dir, exist_ok=True)
    
    base_name = segment["name"]
    output_video = osp.join(output_dir, f"sam2_yolo_restart_{base_name}.mp4")
    output_csv = osp.join(output_dir, f"sam2_yolo_restart_{base_name}.csv")
    
    script_dir = osp.dirname(osp.abspath(__file__))
    project_root = osp.dirname(script_dir)  # Go up one level from sam2_scripts to project root
    
    cmd = [
        sys.executable,
        osp.join(script_dir, "sam2_yolo_restart.py"),
        "--video_path", video_path,
        "--txt_path", txt_path,
        "--model_path", model_path_abs,
        "--yolo_weights", yolo_weights_abs,
        "--output_video", output_video,
        "--output_csv", output_csv,
        "--baseline_frames", str(baseline_frames),
        "--area_tolerance", str(area_tolerance),
        "--yolo_imgsz", str(yolo_imgsz),
        "--yolo_conf", str(yolo_conf),
        "--yolo_iou", str(yolo_iou),
        "--segment_size", str(segment_size),
        "--restart_lookback", str(restart_lookback),
        "--segment_start_iou_threshold", str(segment_start_iou_threshold)
    ]
    
    if not save_video:
        cmd.append("--no-save_video")
    else:
        cmd.append("--save_video")
    
    print(f"\n{'='*60}")
    print(f"Running SAM2 + YOLO Restart for {segment['name']}")
    print(f"{'='*60}")
    
    start_time = time.time()
    try:
        result = subprocess.run(
            cmd,
            cwd=project_root,  # Run from project root so relative paths work
            check=True,
            capture_output=False,
            text=True
        )
        elapsed = time.time() - start_time
        print(f"Completed in {elapsed:.2f} seconds")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Error running SAM2 + YOLO Restart (exit code {e.returncode})")
        return False
    except Exception as e:
        print(f"Unexpected error running SAM2 + YOLO Restart: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Batch inference for multiple segments")
    parser.add_argument("--data_dir", type=str, default="4_fish_data", help="Directory containing segment subdirectories")
    parser.add_argument("--model_path", type=str, default="sam2/checkpoints/sam2.1_hiera_tiny.pt", help="Path to SAM2 model checkpoint")
    parser.add_argument("--yolo_weights", type=str, default="yolo_finetune/runs/train/yolo_occlusion_v10x/weights/best.pt", help="Path to YOLO model weights")
    parser.add_argument("--modes", type=str, nargs="+", choices=["pure", "inplace", "restart", "all"],
                       default=["pure", "restart"], help="Tracking modes to run")
    parser.add_argument("--baseline_frames", type=int, default=15, help="Number of frames for baseline area calculation")
    parser.add_argument("--area_tolerance", type=float, default=0.35, help="Area tolerance for anomaly detection")
    parser.add_argument("--yolo_imgsz", type=int, default=960, help="YOLO input image size")
    parser.add_argument("--yolo_conf", type=float, default=0.25, help="YOLO confidence threshold")
    parser.add_argument("--yolo_iou", type=float, default=0.6, help="YOLO IoU threshold")
    parser.add_argument("--segment_size", type=int, default=500, help="Segment size in frames")
    parser.add_argument("--restart_lookback", type=int, default=5, help="Number of frames to look back when restarting after anomaly (restart mode only)")
    parser.add_argument("--segment_start_iou_threshold", type=float, default=0.5, help="IoU threshold for matching YOLO detections with previous segment bboxes at segment start (restart mode only)")
    parser.add_argument("--save_video", action="store_true", default=True, help="Save visualization videos")
    parser.add_argument("--skip_existing", action="store_true", help="Skip segments that already have output files")
    
    args = parser.parse_args()
    
    if "all" in args.modes:
        modes_to_run = ["pure", "inplace", "restart"]
    else:
        modes_to_run = args.modes
    
    if not osp.exists(args.model_path):
        print(f"Error: SAM2 model file not found: {args.model_path}")
        return
    
    if "inplace" in modes_to_run or "restart" in modes_to_run:
        if not osp.exists(args.yolo_weights):
            print(f"Error: YOLO weights file not found: {args.yolo_weights}")
            return
    
    segments = find_segment_directories(args.data_dir)
    
    if not segments:
        print("No segments found. Exiting.")
        return
    
    print(f"\nFound {len(segments)} segments to process")
    print(f"Modes to run: {', '.join(modes_to_run)}")
    print(f"Segment size: {args.segment_size} frames")
    if "restart" in modes_to_run:
        print(f"Restart lookback: {args.restart_lookback} frames")
        print(f"Segment start IoU threshold: {args.segment_start_iou_threshold}")
    
    total_start = time.time()
    stats = {"success": 0, "failed": 0, "skipped": 0}
    
    for i, segment in enumerate(segments, 1):
        print(f"\n{'#'*60}")
        print(f"Processing segment {i}/{len(segments)}: {segment['name']}")
        print(f"{'#'*60}")
        
        if "pure" in modes_to_run:
            output_csv = osp.join(segment["output_dir"], f"sam2_pure_{segment['name']}.csv")
            if args.skip_existing and osp.exists(output_csv):
                print(f"Skipping pure mode (output exists)")
                stats["skipped"] += 1
            else:
                if run_sam2_pure(segment, args.model_path, args.save_video, args.segment_size):
                    stats["success"] += 1
                else:
                    stats["failed"] += 1
        
        if "inplace" in modes_to_run:
            output_csv = osp.join(segment["output_dir"], f"sam2_yolo_inplace_{segment['name']}.csv")
            if args.skip_existing and osp.exists(output_csv):
                print(f"Skipping inplace mode (output exists)")
                stats["skipped"] += 1
            else:
                if run_sam2_yolo_inplace(
                    segment, args.model_path, args.yolo_weights,
                    args.baseline_frames, args.area_tolerance,
                    args.yolo_imgsz, args.yolo_conf, args.yolo_iou,
                    args.save_video, args.segment_size
                ):
                    stats["success"] += 1
                else:
                    stats["failed"] += 1
        
        if "restart" in modes_to_run:
            output_csv = osp.join(segment["output_dir"], f"sam2_yolo_restart_{segment['name']}.csv")
            if args.skip_existing and osp.exists(output_csv):
                print(f"Skipping restart mode (output exists)")
                stats["skipped"] += 1
            else:
                if run_sam2_yolo_restart(
                    segment, args.model_path, args.yolo_weights,
                    args.baseline_frames, args.area_tolerance,
                    args.yolo_imgsz, args.yolo_conf, args.yolo_iou,
                    args.save_video, args.segment_size,
                    args.restart_lookback, args.segment_start_iou_threshold
                ):
                    stats["success"] += 1
                else:
                    stats["failed"] += 1
    
    total_elapsed = time.time() - total_start
    
    print(f"\n{'='*60}")
    print("Batch processing completed")
    print(f"{'='*60}")
    print(f"Total time: {total_elapsed:.2f} seconds ({total_elapsed/60:.2f} minutes)")
    print(f"Success: {stats['success']}")
    print(f"Failed: {stats['failed']}")
    print(f"Skipped: {stats['skipped']}")


if __name__ == "__main__":
    main()

