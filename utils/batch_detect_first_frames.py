#!/usr/bin/env python3

import os
import sys
import argparse
from pathlib import Path
import glob

# Add utils directory to path for import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detect_first_frame import detect_and_save_bboxes


def batch_detect_first_frames(
    segments_dir,
    model_path,
    conf_thresh=0.25,
    iou_thresh=0.6,
    imgsz=832,
    device='0',
    first_frame_name='first_frame.jpg'
):
    """
    Batch process first frame images in segment directories.
    
    Args:
        segments_dir: Directory containing segment_XXXX subdirectories
        model_path: Path to YOLO model weights
        conf_thresh: Confidence threshold
        iou_thresh: IoU threshold
        imgsz: Input image size
        device: Device to run inference on
        first_frame_name: Name of first frame image file
    """
    # Find all segment directories
    segment_dirs = sorted(glob.glob(os.path.join(segments_dir, "segment_*")))
    
    if not segment_dirs:
        print(f"No segment directories found in: {segments_dir}")
        return
    
    print(f"Found {len(segment_dirs)} segment directories")
    
    processed = 0
    skipped = 0
    failed = 0
    
    for segment_dir in segment_dirs:
        segment_name = os.path.basename(segment_dir)
        first_frame_path = os.path.join(segment_dir, first_frame_name)
        
        if not os.path.exists(first_frame_path):
            print(f"Skipping {segment_name}: {first_frame_name} not found")
            skipped += 1
            continue
        
        # Output paths
        output_txt_path = os.path.join(segment_dir, "bbx.txt")
        output_image_path = os.path.join(segment_dir, "first_frame_with_bboxes.jpg")
        
        print(f"\nProcessing {segment_name}...")
        print(f"  Input: {first_frame_path}")
        print(f"  Output txt: {output_txt_path}")
        print(f"  Output image: {output_image_path}")
        
        try:
            detections = detect_and_save_bboxes(
                image_path=first_frame_path,
                model_path=model_path,
                output_txt_path=output_txt_path,
                output_image_path=output_image_path,
                conf_thresh=conf_thresh,
                iou_thresh=iou_thresh,
                imgsz=imgsz,
                device=device
            )
            print(f"  Success: Detected {len(detections)} objects")
            processed += 1
        except Exception as e:
            print(f"  Failed: {e}")
            failed += 1
    
    print(f"\n{'='*60}")
    print(f"Batch processing complete!")
    print(f"  Processed: {processed}")
    print(f"  Skipped: {skipped}")
    print(f"  Failed: {failed}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Batch process first frame images in segment directories")
    parser.add_argument("--segments-dir", default="4_fish_data", help="Directory containing segment_XXXX subdirectories")
    parser.add_argument("--model", default="yolo_finetune/runs/train/yolo_occlusion_v10x/weights/best.pt", help="YOLO model weights (.pt file)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.6, help="IoU threshold for NMS (default: 0.6)")
    parser.add_argument("--imgsz", type=int, default=928, help="Input image size (default: 832)")
    parser.add_argument("--device", default="0", help="Device to run inference on (default: '0' for GPU)")
    parser.add_argument("--first-frame-name", default="first_frame.jpg", help="Name of first frame image file (default: first_frame.jpg)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.segments_dir):
        raise FileNotFoundError(f"Segments directory not found: {args.segments_dir}")
    
    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model file not found: {args.model}")
    
    batch_detect_first_frames(
        segments_dir=args.segments_dir,
        model_path=args.model,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        first_frame_name=args.first_frame_name
    )


if __name__ == "__main__":
    main()

