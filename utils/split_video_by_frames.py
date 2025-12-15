#!/usr/bin/env python3

import os
import csv
import argparse
from pathlib import Path

import cv2


def read_keypoints_csv(csv_path, start_frame, end_frame, reindex=True, extract_keypoints_only=False):
    """
    Read and filter keypoints CSV for a specific frame range.
    For frames with multiple rows, only the first row is kept.
    Returns header, rows, and max frame index found.
    """
    header = None
    rows = []
    max_frame_idx = -1
    seen_frames = set()
    
    frame_field = None
    keypoint_fields = []
    
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        
        if "Frame" in header:
            frame_field = "Frame"
        elif "frame_idx" in header:
            frame_field = "frame_idx"
        elif "frame_id" in header:
            frame_field = "frame_id"
        else:
            raise ValueError("CSV missing required frame field. Expected: Frame, frame_idx, or frame_id")
        
        if extract_keypoints_only:
            keypoint_fields = [f for f in header if any(kp in f.lower() for kp in ['chin', 'mouth', 'head', 'middle', 'tail', 'x_', 'y_', 'score_'])]
            keypoint_fields = [f for f in keypoint_fields if not f.startswith('electrode')]
            if frame_field not in keypoint_fields:
                keypoint_fields.insert(0, frame_field)
            if "Time" in header:
                keypoint_fields.insert(1, "Time")
        
        for row in reader:
            frame_idx_str = row.get(frame_field, "").strip()
            if not frame_idx_str:
                continue
            
            try:
                frame_idx = int(float(frame_idx_str))
            except (ValueError, TypeError):
                continue
            
            if frame_idx < start_frame or frame_idx > end_frame:
                continue
            
            if frame_idx in seen_frames:
                continue
            
            seen_frames.add(frame_idx)
            
            if extract_keypoints_only:
                new_row = {k: row[k] for k in keypoint_fields if k in row}
            else:
                new_row = dict(row)
            
            if reindex:
                if frame_field in new_row:
                    new_row[frame_field] = str(frame_idx - start_frame)
            
            rows.append(new_row)
            
            if frame_idx > max_frame_idx:
                max_frame_idx = frame_idx
    
    if extract_keypoints_only:
        header = keypoint_fields
    
    return header, rows, max_frame_idx


def write_keypoints_csv(output_path, header, rows):
    """Write keypoints CSV file."""
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def split_video_by_frames(video_path, output_path, start_frame, end_frame,
                         keypoints_csv=None, codec="mp4v", ext=".mp4", 
                         reindex_csv=True, extract_keypoints_only=False):
    """
    Split video by frame range [start_frame, end_frame] (inclusive).
    
    Args:
        video_path: Input video file path
        output_path: Output video file path (without extension)
        start_frame: Start frame index (inclusive)
        end_frame: End frame index (inclusive)
        keypoints_csv: Optional path to keypoints CSV file
        codec: Video codec for output
        ext: Output video file extension
        reindex_csv: Whether to reindex CSV frame_idx from 0
    """
    if end_frame < start_frame:
        raise ValueError("end_frame must be >= start_frame")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else None
    
    if total_frames is not None and end_frame >= total_frames:
        print(f"Warning: end_frame {end_frame} >= total_frames {total_frames}, using {total_frames - 1}")
        end_frame = total_frames - 1
    
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*codec)
    
    video_output = f"{output_path}{ext}"
    first_frame_output = f"{output_path}_first_frame.jpg"
    
    writer = cv2.VideoWriter(video_output, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create output video: {video_output}")
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    first_frame_saved = False
    current_frame = start_frame
    
    while current_frame <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        
        if not first_frame_saved:
            cv2.imwrite(first_frame_output, frame)
            first_frame_saved = True
        
        writer.write(frame)
        current_frame += 1
    
    cap.release()
    writer.release()
    
    if keypoints_csv and os.path.exists(keypoints_csv):
        header, rows, max_idx = read_keypoints_csv(
            keypoints_csv,
            start_frame,
            end_frame,
            reindex=reindex_csv,
            extract_keypoints_only=extract_keypoints_only
        )
        
        if rows:
            csv_output = f"{output_path}_keypoints.csv"
            write_keypoints_csv(csv_output, header, rows)
            print(f"Saved keypoints CSV: {csv_output}")
        else:
            print("Warning: No keypoints found in specified frame range")
    
    print(f"Saved video: {video_output}")
    print(f"Saved first frame: {first_frame_output}")


def main():
    parser = argparse.ArgumentParser(description="Split video by frame range [start_frame, end_frame]")
    parser.add_argument("--video", default="4_fish/video2024-10-24T09_58_36.avi", help="Input video file path")
    parser.add_argument("--output", default="4_fish_data/0-3000", help="Output path")
    parser.add_argument("--start-frame", type=int, default=0, help="Start frame index (inclusive)")
    parser.add_argument("--end-frame", type=int, default=50*60, help="End frame index (inclusive)")
    parser.add_argument("--keypoints-csv", default="4_fish/Data_4fish_2024-10-24T09_58_36.csv", help="Optional keypoints CSV file to split alongside video")
    parser.add_argument("--codec", default="mp4v", help="Video codec (default: mp4v)")
    parser.add_argument("--ext", default=".mp4", help="Output video extension (default: .mp4)")
    parser.add_argument("--no-reindex-csv", action="store_true", help="Do not reindex CSV frame_idx (keep original frame numbers)")
    parser.add_argument("--extract-keypoints-only", action="store_true",
                       help="Extract only keypoint fields (chin, mouth, head, middle, tail) from CSV")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        raise FileNotFoundError(f"Video file not found: {args.video}")
    
    if args.keypoints_csv and not os.path.exists(args.keypoints_csv):
        raise FileNotFoundError(f"Keypoints CSV not found: {args.keypoints_csv}")
    
    split_video_by_frames(
        video_path=args.video,
        output_path=args.output,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        keypoints_csv=args.keypoints_csv,
        codec=args.codec,
        ext=args.ext,
        reindex_csv=not args.no_reindex_csv,
        extract_keypoints_only=args.extract_keypoints_only
    )


if __name__ == "__main__":
    main()

