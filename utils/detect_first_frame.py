#!/usr/bin/env python3

import os
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def detect_and_save_bboxes(
    image_path,
    model_path,
    output_txt_path,
    output_image_path,
    conf_thresh=0.25,
    iou_thresh=0.6,
    imgsz=832,
    device='0'
):
    """
    Run YOLO detection on first frame image and save bboxes.
    
    Args:
        image_path: Path to input image
        model_path: Path to YOLO model weights (.pt file)
        output_txt_path: Path to save bboxes (format: x1 y1 x2 y2 conf, one per line)
        output_image_path: Path to save image with bboxes drawn
        conf_thresh: Confidence threshold
        iou_thresh: IoU threshold for NMS
        imgsz: Input image size for inference
        device: Device to run inference on
    """
    # Load image
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")
    
    image = cv2.imread(image_path)
    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")
    
    print(f"Loaded image: {image_path} (shape: {image.shape})")
    
    # Load YOLO model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    print(f"Loading YOLO model: {model_path}")
    model = YOLO(model_path)
    
    # Run detection
    print(f"Running detection (conf={conf_thresh}, iou={iou_thresh}, imgsz={imgsz})...")
    results = model.predict(
        source=image,
        imgsz=imgsz,
        conf=conf_thresh,
        iou=iou_thresh,
        device=device,
        verbose=False,
        stream=False
    )[0]
    
    # Extract detections
    detections = []
    if results.boxes is not None:
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0].cpu().numpy())
            cls = int(box.cls[0].cpu().numpy())
            
            detections.append({
                'bbox': [float(x1), float(y1), float(x2), float(y2)],
                'conf': conf,
                'cls': cls
            })
    
    # Sort by confidence (descending)
    detections.sort(key=lambda d: -d['conf'])
    
    print(f"Detected {len(detections)} objects")
    
    # Save bboxes to txt file
    output_txt_dir = os.path.dirname(output_txt_path)
    if output_txt_dir:
        os.makedirs(output_txt_dir, exist_ok=True)
    
    with open(output_txt_path, 'w') as f:
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            # Convert to x, y, w, h format (top-left corner + width/height)
            x = x1
            y = y1
            w = x2 - x1
            h = y2 - y1
            # Format: x, y, w, h (comma-separated, no confidence)
            f.write(f"{x:.2f}, {y:.2f}, {w:.2f}, {h:.2f}\n")
    
    print(f"Saved {len(detections)} bboxes to: {output_txt_path}")
    
    # Draw bboxes on image
    image_with_boxes = image.copy()
    
    # Color for bboxes (BGR format)
    colors = [
        (0, 255, 0),      # Green
        (255, 0, 0),      # Blue
        (0, 0, 255),      # Red
        (255, 255, 0),    # Cyan
        (255, 0, 255),    # Magenta
        (0, 255, 255),    # Yellow
    ]
    
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = [int(round(v)) for v in det['bbox']]
        conf = det['conf']
        cls = det['cls']
        
        # Choose color
        color = colors[i % len(colors)]
        
        # Draw bbox
        cv2.rectangle(image_with_boxes, (x1, y1), (x2, y2), color, 2)
        
        # Draw label with confidence
        label = f"Fish {i+1}: {conf:.2f}"
        font_scale = 0.6
        thickness = 1
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        
        # Background rectangle for text
        cv2.rectangle(
            image_with_boxes,
            (x1, y1 - text_height - 4),
            (x1 + text_width, y1),
            color,
            -1
        )
        
        # Text
        cv2.putText(
            image_with_boxes,
            label,
            (x1, y1 - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness
        )
    
    # Save image with bboxes
    output_image_dir = os.path.dirname(output_image_path)
    if output_image_dir:
        os.makedirs(output_image_dir, exist_ok=True)
    
    cv2.imwrite(output_image_path, image_with_boxes)
    print(f"Saved image with bboxes to: {output_image_path}")
    
    return detections


def main():
    parser = argparse.ArgumentParser(
        description="Run YOLO detection on first frame image and save bboxes"
    )
    parser.add_argument("--image", default="4_fish_data/segment_0002/first_frame.jpg", help="Input image file path")
    parser.add_argument("--model", default="yolo_finetune/runs/train/yolo_occlusion_v10x/weights/best.pt", help="YOLO model weights (.pt file)")
    parser.add_argument("--output-txt", default="4_fish_data/segment_0002/bbx.txt", help="Output txt file path for bboxes (bbx.txt format: x, y, w, h)")
    parser.add_argument("--output-image", default="4_fish_data/segment_0002/bbx_0002_00000.jpg", help="Output image path with bboxes drawn")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou", type=float, default=0.6, help="IoU threshold for NMS (default: 0.6)")
    parser.add_argument("--imgsz", type=int, default=928, help="Input image size (default: 928)")
    parser.add_argument("--device", default="0", help="Device to run inference on (default: '0' for GPU)")
    
    args = parser.parse_args()
    
    detect_and_save_bboxes(
        image_path=args.image,
        model_path=args.model,
        output_txt_path=args.output_txt,
        output_image_path=args.output_image,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        imgsz=args.imgsz,
        device=args.device
    )


if __name__ == "__main__":
    main()

