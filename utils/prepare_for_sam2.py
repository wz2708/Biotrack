#!/usr/bin/env python3

import os
import argparse
import glob
import cv2
from pathlib import Path


def convert_bbox_format(input_txt, output_txt):
    """
    Convert bbox format from x1, y1, x2, y2 to x, y, w, h.
    
    Args:
        input_txt: Path to input txt file (format: x1, y1, x2, y2)
        output_txt: Path to output txt file (format: x, y, w, h)
    """
    with open(input_txt, 'r') as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]
    
    converted_lines = []
    for line in lines:
        parts = [p.strip() for p in line.split(',')]
        if len(parts) >= 4:
            x1, y1, x2, y2 = map(float, parts[:4])
            x = x1
            y = y1
            w = x2 - x1
            h = y2 - y1
            converted_lines.append(f"{x:.2f}, {y:.2f}, {w:.2f}, {h:.2f}\n")
    
    output_dir = os.path.dirname(output_txt)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    with open(output_txt, 'w') as f:
        f.writelines(converted_lines)
    
    print(f"Converted {len(converted_lines)} bboxes: {input_txt} -> {output_txt}")


def extract_frames_from_video(video_path, frames_dir, max_frames=None):
    """
    Extract frames from video to frames directory.
    
    Args:
        video_path: Path to video file
        frames_dir: Output directory for frames
        max_frames: Maximum number of frames to extract (None = all)
    """
    os.makedirs(frames_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if max_frames is not None and frame_count >= max_frames:
            break
        
        frame_path = os.path.join(frames_dir, f"{frame_count:06d}.jpg")
        cv2.imwrite(frame_path, frame)
        frame_count += 1
    
    cap.release()
    print(f"Extracted {frame_count} frames from {video_path} to {frames_dir}")


def prepare_segment_for_sam2(segment_dir, video_name="segment_*.mp4", 
                             detections_name="detections.txt",
                             create_frames=True, max_frames=None):
    """
    Prepare a segment directory for SAM2 scripts.
    
    Args:
        segment_dir: Segment directory path
        video_name: Video file pattern (default: segment_*.mp4)
        detections_name: Detections txt file name (default: detections.txt)
        create_frames: Whether to create frames directory from video
        max_frames: Maximum frames to extract (None = all)
    """
    segment_dir = Path(segment_dir)
    
    # 1. Convert detections.txt to bbx.txt
    detections_path = segment_dir / detections_name
    bbx_path = segment_dir / "bbx.txt"
    
    if detections_path.exists():
        convert_bbox_format(str(detections_path), str(bbx_path))
    else:
        print(f"Warning: {detections_path} not found, skipping bbox conversion")
    
    # 2. Create frames directory from video
    if create_frames:
        frames_dir = segment_dir / "frames"
        video_files = list(segment_dir.glob(video_name))
        
        if video_files:
            video_path = video_files[0]  # Use first matching video
            if not frames_dir.exists() or len(list(frames_dir.glob("*.jpg"))) == 0:
                extract_frames_from_video(str(video_path), str(frames_dir), max_frames)
            else:
                print(f"Frames directory already exists: {frames_dir}")
        else:
            print(f"Warning: No video file matching {video_name} found in {segment_dir}")


def batch_prepare_segments(segments_dir, video_name="segment_*.mp4",
                          detections_name="detections.txt",
                          create_frames=True, max_frames=None):
    """
    Batch prepare all segment directories for SAM2 scripts.
    
    Args:
        segments_dir: Root directory containing segment_XXXX subdirectories
        video_name: Video file pattern
        detections_name: Detections txt file name
        create_frames: Whether to create frames directory
        max_frames: Maximum frames to extract per segment
    """
    segments_dir = Path(segments_dir)
    segment_dirs = sorted(segments_dir.glob("segment_*"))
    
    if not segment_dirs:
        print(f"No segment directories found in: {segments_dir}")
        return
    
    print(f"Found {len(segment_dirs)} segment directories")
    
    for segment_dir in segment_dirs:
        print(f"\nProcessing {segment_dir.name}...")
        try:
            prepare_segment_for_sam2(
                segment_dir,
                video_name=video_name,
                detections_name=detections_name,
                create_frames=create_frames,
                max_frames=max_frames
            )
        except Exception as e:
            print(f"Error processing {segment_dir.name}: {e}")
    
    print(f"\n{'='*60}")
    print(f"Batch preparation complete!")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare segment directories for SAM2 scripts"
    )
    parser.add_argument("--segments-dir", required=True,
                       help="Directory containing segment_XXXX subdirectories")
    parser.add_argument("--video-name", default="segment_*.mp4",
                       help="Video file pattern (default: segment_*.mp4)")
    parser.add_argument("--detections-name", default="detections.txt",
                       help="Detections txt file name (default: detections.txt)")
    parser.add_argument("--no-frames", action="store_true",
                       help="Skip creating frames directory")
    parser.add_argument("--max-frames", type=int, default=None,
                       help="Maximum frames to extract per segment (default: all)")
    
    args = parser.parse_args()
    
    batch_prepare_segments(
        segments_dir=args.segments_dir,
        video_name=args.video_name,
        detections_name=args.detections_name,
        create_frames=not args.no_frames,
        max_frames=args.max_frames
    )


if __name__ == "__main__":
    main()

