#!/usr/bin/env python3

import os
import csv
import argparse
from pathlib import Path
from collections import defaultdict

import cv2


def read_keypoints_csv(csv_path, start_frame, end_frame, reindex=True, extract_keypoints_only=False):
    """
    Read and filter keypoints CSV for a specific frame range.
    For frames with multiple rows, only the first row is kept.
    Returns header, rows, and max frame index found.
    
    Args:
        csv_path: Path to keypoints CSV file
        start_frame: Start frame index (inclusive)
        end_frame: End frame index (inclusive)
        reindex: Whether to reindex frame numbers from 0
        extract_keypoints_only: Whether to extract only keypoint fields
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


def split_video_by_minutes(video_path, output_dir, minutes_per_segment, 
                          keypoints_csv=None, start_minute=0, end_minute=None,
                          codec="mp4v", ext=".mp4", reindex_csv=True, extract_keypoints_only=False):
    """
    Split video into segments of N minutes each.
    
    Args:
        video_path: Input video file path
        output_dir: Output directory for segments
        minutes_per_segment: Number of minutes per segment
        keypoints_csv: Optional path to keypoints CSV file
        start_minute: Start from this minute (inclusive)
        end_minute: End at this minute (exclusive), None means to end
        codec: Video codec for output
        ext: Output video file extension
        reindex_csv: Whether to reindex CSV frame_idx from 0 for each segment
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else None
    
    frames_per_segment = int(round(fps * 60.0 * minutes_per_segment))
    if frames_per_segment <= 0:
        raise RuntimeError(f"Invalid frames per segment: {frames_per_segment}")
    
    if total_frames is not None:
        total_minutes = (total_frames - 1) // int(round(fps * 60.0)) + 1
        if end_minute is None:
            end_minute = total_minutes
        else:
            end_minute = min(end_minute, total_minutes)
    else:
        if end_minute is None:
            end_minute = 10000
    
    os.makedirs(output_dir, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*codec)
    
    current_segment = None
    writer = None
    first_frame_saved = False
    frame_count = 0
    segments_created = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        current_minute = frame_count // int(round(fps * 60.0))
        segment_index = current_minute // minutes_per_segment
        
        if segment_index < start_minute:
            frame_count += 1
            continue
        
        if segment_index >= end_minute:
            break
        
        if current_segment != segment_index:
            if writer is not None:
                writer.release()
            
            segment_dir = os.path.join(output_dir, f"segment_{segment_index:04d}")
            os.makedirs(segment_dir, exist_ok=True)
            
            video_name = f"segment_{segment_index:04d}{ext}"
            video_path_out = os.path.join(segment_dir, video_name)
            first_frame_path = os.path.join(segment_dir, "first_frame.jpg")
            
            writer = cv2.VideoWriter(video_path_out, fourcc, fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError(f"Cannot create output video: {video_path_out}")
            
            first_frame_saved = False
            current_segment = segment_index
            segments_created.append(segment_index)
        
        if not first_frame_saved:
            cv2.imwrite(first_frame_path, frame)
            first_frame_saved = True
        
        writer.write(frame)
        frame_count += 1
    
    cap.release()
    if writer is not None:
        writer.release()
    
    if keypoints_csv and os.path.exists(keypoints_csv):
        for seg_idx in segments_created:
            # Calculate actual frame range for this segment
            actual_start_minute = seg_idx * minutes_per_segment
            actual_end_minute = (seg_idx + 1) * minutes_per_segment
            seg_start_frame = int(round(actual_start_minute * fps * 60.0))
            seg_end_frame = int(round(actual_end_minute * fps * 60.0)) - 1
            
            header, rows, max_idx = read_keypoints_csv(
                keypoints_csv, 
                seg_start_frame,
                seg_end_frame,
                reindex=reindex_csv,
                extract_keypoints_only=extract_keypoints_only
            )
            
            if rows:
                segment_dir = os.path.join(output_dir, f"segment_{seg_idx:04d}")
                csv_output = os.path.join(segment_dir, f"keypoints_segment_{seg_idx:04d}.csv")
                write_keypoints_csv(csv_output, header, rows)
                print(f"Saved keypoints CSV for segment {seg_idx}: {csv_output}")
    
    return segments_created


def main():
    parser = argparse.ArgumentParser(
        description="Split video into segments of N minutes each"
    )
    parser.add_argument("--video", default="4_fish/video2024-10-24T09_58_36.avi", help="Input video file path")
    parser.add_argument("--output-dir", default="4_fish_data", help="Output directory for segments")
    parser.add_argument("--minutes", type=int, default=1, help="Number of minutes per segment (default: 1)")
    parser.add_argument("--keypoints-csv", default="4_fish/Data_4fish_2024-10-24T09_58_36.csv", help="Optional keypoints CSV file to split alongside video")
    parser.add_argument("--start-minute", type=int, default=0, help="Start from this minute (inclusive, default: 0)")
    parser.add_argument("--end-minute", type=int, default=None, help="End at this minute (exclusive, default: to end)")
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
    
    segments = split_video_by_minutes(
        video_path=args.video,
        output_dir=args.output_dir,
        minutes_per_segment=args.minutes,
        keypoints_csv=args.keypoints_csv,
        start_minute=args.start_minute,
        end_minute=args.end_minute,
        codec=args.codec,
        ext=args.ext,
        reindex_csv=not args.no_reindex_csv,
        extract_keypoints_only=args.extract_keypoints_only
    )
    
    print(f"Created {len(segments)} segments in {args.output_dir}")
    print(f"Segments: {segments}")


if __name__ == "__main__":
    main()

