#!/usr/bin/env python3

import os
import csv
import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_keypoints_from_row(row, num_fish=4):
    """
    Parse keypoints from a CSV row.
    
    Returns:
        dict: {fish_id: {keypoint_name: (x, y, score)}}
    """
    keypoints = {}
    
    keypoint_names = ['chin', 'mouth', 'head', 'middle', 'tail']
    
    for fish_id in range(1, num_fish + 1):
        fish_keypoints = {}
        for kp_name in keypoint_names:
            x_key = f"{kp_name}_x_{fish_id}"
            y_key = f"{kp_name}_y_{fish_id}"
            score_key = f"{kp_name}_score_{fish_id}"
            
            if x_key in row and y_key in row and score_key in row:
                try:
                    x = float(row[x_key])
                    y = float(row[y_key])
                    score = float(row[score_key])
                    
                    # Only include valid keypoints (score > 0 and coordinates > 0)
                    if score > 0 and x > 0 and y > 0:
                        fish_keypoints[kp_name] = (x, y, score)
                except (ValueError, TypeError):
                    pass
        
        if fish_keypoints:
            keypoints[fish_id] = fish_keypoints
    
    return keypoints


def draw_keypoints_on_frame(frame, keypoints, colors=None):
    """
    Draw keypoints on a frame.
    
    Args:
        frame: BGR image
        keypoints: dict from parse_keypoints_from_row
        colors: list of BGR colors for each fish (default: auto-generated)
    """
    if colors is None:
        # Generate distinct colors for each fish
        colors = [
            (0, 255, 0),      # Green for fish 1
            (255, 0, 0),      # Blue for fish 2
            (0, 0, 255),      # Red for fish 3
            (255, 255, 0),    # Cyan for fish 4
        ]
    
    # Keypoint connection order (chin -> mouth -> head -> middle -> tail)
    connection_order = ['chin', 'mouth', 'head', 'middle', 'tail']
    
    for fish_id, fish_kps in keypoints.items():
        color = colors[(fish_id - 1) % len(colors)]
        
        # Draw keypoints
        for kp_name, (x, y, score) in fish_kps.items():
            x, y = int(round(x)), int(round(y))
            if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                # Draw circle for keypoint
                radius = max(3, int(score * 5))  # Radius based on confidence
                cv2.circle(frame, (x, y), radius, color, -1)
                cv2.circle(frame, (x, y), radius + 1, (255, 255, 255), 1)
        
        # Draw connections between keypoints
        prev_point = None
        for kp_name in connection_order:
            if kp_name in fish_kps:
                x, y, _ = fish_kps[kp_name]
                x, y = int(round(x)), int(round(y))
                if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                    if prev_point is not None:
                        cv2.line(frame, prev_point, (x, y), color, 2)
                    prev_point = (x, y)
        
        # Draw fish ID label
        if fish_kps:
            # Use chin position for label
            if 'chin' in fish_kps:
                x, y, _ = fish_kps['chin']
                x, y = int(round(x)), int(round(y))
                if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                    label = f"Fish {fish_id}"
                    font_scale = 0.5
                    thickness = 1
                    (text_width, text_height), baseline = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                    )
                    cv2.rectangle(
                        frame,
                        (x - 2, y - text_height - 4),
                        (x + text_width + 2, y + baseline),
                        color,
                        -1
                    )
                    cv2.putText(
                        frame,
                        label,
                        (x, y - 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale,
                        (255, 255, 255),
                        thickness
                    )


def visualize_keypoints_on_video(video_path, keypoints_csv, output_path,
                                  num_fish=4, frame_skip=1, max_frames=None):
    """
    Visualize keypoints on video.
    
    Args:
        video_path: Input video file
        keypoints_csv: Keypoints CSV file
        output_path: Output video file
        num_fish: Number of fish (default: 4)
        frame_skip: Process every Nth frame (default: 1, process all frames)
        max_frames: Maximum number of frames to process (None = all)
    """
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Read keypoints CSV
    keypoints_dict = {}
    frame_field = None
    
    with open(keypoints_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        
        # Detect frame field
        if "Frame" in header:
            frame_field = "Frame"
        elif "frame_idx" in header:
            frame_field = "frame_idx"
        elif "frame_id" in header:
            frame_field = "frame_id"
        else:
            raise ValueError("CSV missing required frame field. Expected: Frame, frame_idx, or frame_id")
        
        for row in reader:
            frame_idx_str = row.get(frame_field, "").strip()
            if not frame_idx_str:
                continue
            
            try:
                frame_idx = int(float(frame_idx_str))
            except (ValueError, TypeError):
                continue
            
            keypoints = parse_keypoints_from_row(row, num_fish)
            if keypoints:
                keypoints_dict[frame_idx] = keypoints
    
    print(f"Loaded {len(keypoints_dict)} frames with keypoints from CSV")
    print(f"Frame range in CSV: {min(keypoints_dict.keys())} to {max(keypoints_dict.keys())}")
    
    # Create output video writer
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create output video: {output_path}")
    
    # Process video
    frame_count = 0
    processed_count = 0
    frames_with_keypoints = 0
    frames_without_keypoints = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if max_frames is not None and processed_count >= max_frames:
            break
        
        if frame_count % frame_skip != 0:
            frame_count += 1
            continue
        
        # Get keypoints for this frame
        if frame_count in keypoints_dict:
            keypoints = keypoints_dict[frame_count]
            draw_keypoints_on_frame(frame, keypoints)
            frames_with_keypoints += 1
        else:
            frames_without_keypoints += 1
            # Draw warning text
            cv2.putText(
                frame,
                f"No keypoints for frame {frame_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )
        
        # Draw frame number
        cv2.putText(
            frame,
            f"Frame: {frame_count}",
            (10, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )
        
        writer.write(frame)
        processed_count += 1
        frame_count += 1
    
    cap.release()
    writer.release()
    
    print(f"\nVisualization complete!")
    print(f"Total frames processed: {processed_count}")
    print(f"Frames with keypoints: {frames_with_keypoints}")
    print(f"Frames without keypoints: {frames_without_keypoints}")
    print(f"Output saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize keypoints on video to verify synchronization"
    )
    parser.add_argument("--video", default="4_fish_data/segment_0002/segment_0002.mp4", help="Input video file path")
    parser.add_argument("--keypoints-csv", default="4_fish_data/segment_0002/keypoints_segment_0002.csv", help="Keypoints CSV file path")
    parser.add_argument("--output", default="4_fish_data/segment_0002/segment_0002_kp_overlay.mp4", help="Output video file path")
    parser.add_argument("--num-fish", type=int, default=4, help="Number of fish (default: 4)")
    parser.add_argument("--frame-skip", type=int, default=1, help="Process every Nth frame (default: 1)")
    parser.add_argument("--max-frames", type=int, default=None, help="Maximum frames to process (default: all)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video):
        raise FileNotFoundError(f"Video file not found: {args.video}")
    
    if not os.path.exists(args.keypoints_csv):
        raise FileNotFoundError(f"Keypoints CSV not found: {args.keypoints_csv}")
    
    visualize_keypoints_on_video(
        video_path=args.video,
        keypoints_csv=args.keypoints_csv,
        output_path=args.output,
        num_fish=args.num_fish,
        frame_skip=args.frame_skip,
        max_frames=args.max_frames
    )


if __name__ == "__main__":
    main()

